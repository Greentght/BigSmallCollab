"""Per-model replay of the user's retained CE initialization and CUDA draw schedule.

Legacy CE used one RNG for an anchor teacher/student pair.  Record the CUDA
counter increments of both anchor forwards for each native batch size, then
replay a model's own counter positions independently of its new collaborator.
This preserves the CE counterfactual without consuming the new peer's RNG.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from . import mi as fixed


class ReferenceStream:
    def __init__(self, seed, device, cpu_state, offset, deltas, role, samples, batch):
        self.seed, self.device, self.cpu_state = seed, device, cpu_state
        self.offset, self.deltas, self.role = offset, deltas, role
        self.samples, self.batch, self.steps = samples, batch, 0

    @contextmanager
    def use(self, batch):
        batches = (self.samples + self.batch - 1) // self.batch
        index = self.steps % batches
        expected = min(self.batch, self.samples - index * self.batch)
        if batch != expected:
            raise ValueError(f"CE native batch schedule changed: {batch} != {expected}")
        increments = self.deltas[str(batch)]
        start = self.offset + (increments[0] if self.role == 1 else 0)
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        generator.set_offset(start)
        with torch.random.fork_rng(devices=[self.device.index]):
            torch.set_rng_state(self.cpu_state)
            torch.cuda.set_rng_state(generator.get_state(), self.device)
            yield
            actual = torch.cuda.default_generators[self.device.index].get_offset()
            if actual != start + increments[self.role]:
                raise ValueError("A module changed the model forward RNG consumption")
            if not torch.equal(torch.get_rng_state(), self.cpu_state):
                raise ValueError("Unexpected CPU random draws in the retained CUDA CE forward")
        self.offset += sum(increments)
        self.steps += 1

    def save(self):
        return dict(offset=self.offset, steps=self.steps)

    def load(self, state):
        self.offset, self.steps = state["offset"], state["steps"]


class CPUInferenceOnlyStream:
    # Legacy paired replay is defined by CUDA counter offsets.
    def use(self, batch):
        raise RuntimeError(
            "legacy paired RNG replay supports CPU inference only; train with CUDA"
        )

    def save(self):
        return {"runtime": "cpu_inference_only"}

    def load(self, state):
        if state != {"runtime": "cpu_inference_only"}:
            raise ValueError("invalid CPU inference-only RNG state")


class IsolatedStream:
    def __init__(self, rng):
        self.rng = rng

    def use(self, batch):
        return self.rng.use()

    def save(self):
        return self.rng.save()

    def load(self, state):
        self.rng.load(state)


def adapter(name, dataset, channels, device, native):
    import config
    from models import get_adapter

    if name in ("cbramod", "neurogpt"):
        # A legacy student's random stream includes the original teacher's forward.
        rate = (
            native["head_dropout"]
            if "head_dropout" in native
            else native["randomness"]["anchor_head_dropout"]
        )
    if name == "neurogpt":
        exp, _, _ = fixed._load_spec(fixed.DEFAULT_CONFIG, dataset)
        return fixed._adapter_for(dataset, channels, device, exp, rate)[0]
    cfg = config.load_model_config(name, dataset, "fewshot")
    if name == "cbramod":
        cfg["dropout"] = rate
    if name == "eegnet" and "dropout_rate" in native:
        cfg["dropout_rate"] = native["dropout_rate"]
    cfg.update(in_channels=45 if name == "mirepnet" else channels, samples=1000)
    if name == "mirepnet":
        cfg["skip_preprocess"] = True
    return get_adapter(name, device=device, dataset_name=dataset, **cfg)


def build(name, dataset, split, classes, seed, device, reference):
    identity = reference["identity"]
    rng_recipe = reference["parameters"]["randomness"]
    if rng_recipe["implementation"] == "model_isolated_streams_v1":
        parameters = reference["parameters"]
        if name == "eegnet" and "dropout_rate" in parameters:
            model_seed = seed + rng_recipe["model_seed_offset"]
            a = adapter(
                name,
                dataset,
                int(split["x_cal_raw"].shape[1]),
                device,
                parameters,
            )
            with fixed.initialization_rng(model_seed, device):
                model = a.build(classes)
            rng = fixed.ModelRNG(
                model_seed + rng_recipe["model_dropout_seed_offset"], device
            )
            init = dict(
                source_protocol=rng_recipe,
                runtime="independent_reference_stream_with_final_dropout",
                initial_model_sha256=fixed.state_hash(model),
            )
        else:
            a, model, rng, init = fixed.build_model(
                name,
                dataset,
                split["x_cal_raw"].shape[1],
                classes,
                seed,
                device,
                parameters,
            )
        expected = (identity.get("initial_hashes") or {}).get(name)
        if expected is not None and init["initial_model_sha256"] != expected:
            raise ValueError("Independent CE initialization hash differs")
        return (
            a,
            model,
            IsolatedStream(rng),
            dict(
                source_protocol=rng_recipe,
                runtime="isolated_reference_stream",
                initial_model_sha256=init["initial_model_sha256"],
            ),
        )
    if rng_recipe["implementation"] != "legacy_pair_global_stream_v1":
        raise ValueError("Unknown retained CE randomness implementation")
    names = identity["pair"].split("_")
    if device.type == "cpu":
        if name not in names:
            raise ValueError("Model does not belong to its retained CE anchor")
        own = names.index(name)
        channels = int(split["x_cal_raw"].shape[1])
        with fixed.initialization_rng(seed, device):
            adapters = [
                adapter(n, dataset, channels, device, reference["parameters"])
                for n in names
            ]
            models = [item.build(classes) for item in adapters]
        selected = models[own]
        return (
            adapters[own],
            selected,
            CPUInferenceOnlyStream(),
            dict(
                source_protocol=rng_recipe,
                runtime="cpu_inference_only",
                anchor_pair=identity["pair"],
                initial_model_sha256=fixed.state_hash(selected),
            ),
        )
    if name not in names:
        raise ValueError("Model does not belong to its retained CE anchor")
    own = names.index(name)
    channels = int(split["x_cal_raw"].shape[1])
    batch = int(reference["parameters"]["batch_size"])
    samples = len(split["y_cal"])
    sizes = sorted({min(batch, samples), samples % batch} - {0})
    with fixed.initialization_rng(seed, device):
        adapters = [adapter(n, dataset, channels, device, reference["parameters"]) for n in names]
        models = [a.build(classes) for a in adapters]
        cpu_state = torch.get_rng_state().clone()
        cuda_generator = torch.cuda.default_generators[device.index]
        initial_offset = cuda_generator.get_offset()
        own_initial = {k: v.detach().clone() for k, v in models[own].state_dict().items()}
        own_hash = fixed.state_hash(models[own])
        tensors = [a.preprocess(split["x_cal_raw"]) for a in adapters]
        increments, parity = {}, []
        for size in sizes:
            models[own].load_state_dict(own_initial)
            cuda_generator.set_offset(initial_offset)
            offsets = [cuda_generator.get_offset()]
            expected_logits = None
            with torch.no_grad():
                for index, (a, model, values) in enumerate(zip(adapters, models, tensors)):
                    z = a.forward(model, values[:size].to(device))[1]
                    if index == own:
                        expected_logits = z.detach().clone()
                    offsets.append(cuda_generator.get_offset())
            if not torch.equal(cpu_state, torch.get_rng_state()):
                raise ValueError("Anchor CUDA CE forward unexpectedly draws CPU randomness")
            increments[str(size)] = [offsets[1] - offsets[0], offsets[2] - offsets[1]]
            models[own].load_state_dict(own_initial)
            generator = torch.Generator(device=device).manual_seed(seed)
            generator.set_offset(initial_offset + (increments[str(size)][0] if own else 0))
            torch.cuda.set_rng_state(generator.get_state(), device)
            with torch.no_grad():
                actual = adapters[own].forward(models[own], tensors[own][:size].to(device))[1]
            torch.testing.assert_close(actual, expected_logits, rtol=0, atol=0)
            parity.append(dict(batch=size, exact_logits=True))
        models[own].load_state_dict(own_initial)
        if fixed.state_hash(models[own]) != own_hash:
            raise ValueError("RNG tracing changed initial model parameters or buffers")
        selected, a = models[own], adapters[own]
    stream = ReferenceStream(
        seed, device, cpu_state, initial_offset, increments, own, samples, batch
    )
    details = dict(
        source_protocol=rng_recipe,
        runtime="independent_replay_of_retained_pair_rng",
        anchor_pair=identity["pair"],
        initial_model_sha256=own_hash,
        initial_cuda_offset=initial_offset,
        counter_increments=increments,
        native_batch_size=batch,
        native_forward_parity=parity,
    )
    return a, selected, stream, details
