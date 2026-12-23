"""Unit tests for literal official CBraMod_TASTEFUL reproduction."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
             'BIGSMALLCOLLAB_CPU_THREADS'):
    os.environ[_key] = '1'

import torch
from collab.official_tasteful import (
    OFFICIAL_CBRAMOD_BUDGETS,
    OfficialCBraModTASTEFUL,
    extract_tasteful_saliency,
)


def test_official_budgets_and_no_scale_sharpness():
    torch.manual_seed(0)
    feats = [torch.randn(4, 22, 4, 200) for _ in range(12)]
    for cfg in OFFICIAL_CBRAMOD_BUDGETS:
        m = OfficialCBraModTASTEFUL(
            out_dim=2, in_channels=22,
            dim_size=cfg['dim_size'], heads=cfg['heads'],
            use_scale=False,
        )
        assert torch.allclose(m.prompt_embeddings, torch.zeros_like(m.prompt_embeddings))
        logits, z, attn = m(feats)
        assert logits.shape == (4, 2)
        assert z.shape == (4, cfg['dim_size'])
        assert attn.shape == (12, 4, cfg['heads'], 5, 22, 4)
        _, p_ch, p_t = extract_tasteful_saliency(attn)
        assert torch.allclose(p_ch.sum(-1), torch.ones(4), atol=1e-5)
        assert torch.allclose(p_t.sum(-1), torch.ones(4), atol=1e-5)

    # Confirm unscaled QK-Norm produces lower entropy (sharper attention) than scaled QK-Norm.
    torch.manual_seed(7)
    m_noscale = OfficialCBraModTASTEFUL(out_dim=2, in_channels=22, dim_size=80, heads=8, use_scale=False).eval()
    torch.manual_seed(7)
    m_scaled = OfficialCBraModTASTEFUL(out_dim=2, in_channels=22, dim_size=80, heads=8, use_scale=True).eval()
    m_scaled.load_state_dict(m_noscale.state_dict())
    with torch.no_grad():
        _, _, a_no = m_noscale(feats)
        _, _, a_sc = m_scaled(feats)
    # Compare single-layer token entropy (layers 1..11 after prompt breaks zero init at layer 0)
    ent_no = -(a_no[1:] * a_no[1:].clamp_min(1e-12).log()).sum(dim=(-2, -1)).mean()
    ent_sc = -(a_sc[1:] * a_sc[1:].clamp_min(1e-12).log()).sum(dim=(-2, -1)).mean()
    assert float(ent_no) < float(ent_sc)
