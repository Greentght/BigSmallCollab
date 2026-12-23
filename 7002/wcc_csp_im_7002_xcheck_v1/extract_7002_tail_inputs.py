from pathlib import Path
import hashlib
import io
import json
import tarfile

archive=Path("/data/llx/BigSmallcollab/migrations/wcc_csp_im_7002_xcheck_v1/tail_inputs_v2.tar.gz")
root=Path("/data/llx/BigSmallcollab")
manifest_out=Path("/data/llx/BigSmallcollab/migrations/wcc_csp_im_7002_xcheck_v1/tail_input_transfer_manifest.json")
with tarfile.open(archive,"r:gz") as tar:
    members=tar.getmembers()
    meta_member=next((x for x in members if x.name=="7002_tail_input_transfer_manifest.json"),None)
    assert meta_member is not None and meta_member.isfile()
    meta=json.load(tar.extractfile(meta_member))
    assert meta["source_root"]=="/data1/llx/BigSmallcollab"
    assert meta["file_count"]==len(members)-1
    assert not manifest_out.exists()
    for member in members:
        if member.name=="7002_tail_input_transfer_manifest.json":
            continue
        assert member.isfile() and not member.name.startswith("/")
        rel=Path(member.name)
        assert rel.parts[0]=="results" and ".." not in rel.parts
        rec=next(x for x in meta["files"] if x["relative_path"]==member.name)
        stream=tar.extractfile(member)
        data=stream.read()
        assert len(data)==rec["bytes"] and hashlib.sha256(data).hexdigest()==rec["sha256"],member.name
        dst=root/rel
        if dst.exists():
            assert dst.is_file() and hashlib.sha256(dst.read_bytes()).hexdigest()==rec["sha256"],f"destination conflict {dst}"
        else:
            dst.parent.mkdir(parents=True,exist_ok=True)
            with dst.open("xb") as handle:
                handle.write(data)
        assert hashlib.sha256(dst.read_bytes()).hexdigest()==rec["sha256"],dst
    manifest_out.write_text(json.dumps({**meta,"local_root":str(root)},indent=2)+"\n")
print(json.dumps({"installed_or_verified":meta["file_count"],"bytes_source":sum(x["bytes"] for x in meta["files"]),"manifest":str(manifest_out)},indent=2))
