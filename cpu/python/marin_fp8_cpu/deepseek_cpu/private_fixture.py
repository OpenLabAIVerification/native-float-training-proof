"""Prover-only, preparation-only inputs for the unchanged tiny CPU computation.

No training, registration, proof, public manifest or private-value diagnostic is
produced. W0 is an independently sampled finite FP32 input, NOT a reproduction
or proof of Marin's native initialization. Existing numerical functions remain
unchanged. The full private input/proof workflow is a later stage.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import tempfile
import threading

from .private_contract import (PRIVATE_FIXTURE_SCHEMA, MAX_PRIVATE_JSON_BYTES,
    RECORD_SLOTS, BYTES_PER_RECORD, MAX_OCTAL_SYMBOLS, public_architecture,
    public_preparation_status, validate_private_fixture_envelope)

FILE_NAME = "fixture.private.json"
_PENDING_FILE_NAME = ".fixture.pending"
MAX_SOURCE_BYTES = 16 << 20
MAX_DECODED_BYTES = 64 << 20
_HEX = re.compile(r"[0-9a-f]+\Z")
_SAMPLER = {
    "id": "hmac-sha256-private-given-W0-dyadic-v1",
    "W0_statement": "given-finite-fp32-W0-not-a-seed-initializer-proof",
    "non_gain_coordinates": "signed24-bit-times-2^-28",
    "normalization_gains": "FP32-one",
    "training_rng": "private-u32-seed-existing-Threefry-initial-key-rule",
    "data_order": "existing-earliest-two-window-unmasked-ID-coverage-rule",
}


class PrivateFixtureError(ValueError):
    """Fixed diagnostics only: never include private values, keys or paths."""


class ProverOnlyFixture:
    """Explicit private access; ordinary repr/JSON cannot reveal the payload."""
    __slots__ = ("_payload",)
    def __init__(self, payload):
        self._payload = validate_private_fixture(payload)
    def __repr__(self):
        return "<ProverOnlyFixture: private inputs; preparation only>"
    def private_payload(self):
        return deepcopy(self._payload)


class _Stream:
    def __init__(self, seed, domain):
        self.seed, self.domain, self.counter, self.buffer = seed, domain, 0, b""
    def read(self, count):
        while len(self.buffer) < count:
            block=hmac.new(self.seed, self.domain+b"\x00"+self.counter.to_bytes(8,"big"), hashlib.sha256).digest()
            self.counter += 1
            self.buffer += block
        value, self.buffer=self.buffer[:count],self.buffer[count:]
        return value
    def below(self, limit):
        if not 0 < limit < 1 << 32:
            raise PrivateFixtureError("private sampling bound")
        ceiling=(1<<32)-((1<<32)%limit)
        while True:
            value=int.from_bytes(self.read(4),"little")
            if value<ceiling:
                return value%limit


def _fields(value, keys):
    if type(value) is not dict or set(value)!=set(keys):
        raise PrivateFixtureError("private field inventory")


def _uint(value, limit):
    if type(value) is not int or not 0 <= value <= limit:
        raise PrivateFixtureError("private integer domain")
    return value


def _hex(value, length):
    if type(value) is not str or len(value)!=length or _HEX.fullmatch(value) is None:
        raise PrivateFixtureError("private hexadecimal encoding")
    return value


def _word(value):
    return struct.unpack("<I",struct.pack("<f",value))[0]


def _tensor(dtype, values, *, layout=None):
    value={"dtype":dtype,"shape":[len(values)],"words_hex":[f"{x:08x}"for x in values]}
    if layout is not None:
        value["layout"]=deepcopy(layout)
    return value


def _layout(layout):
    # This public parameter ordering is frozen by the architecture adapter.
    if not _same(_LAYOUT,layout):
        raise PrivateFixtureError("private master architecture layout")
    return deepcopy(_LAYOUT)


def _same(expected,actual):
    if type(expected)is not type(actual):return False
    if type(expected)is dict:
        return set(expected)==set(actual)and all(_same(v,actual[k])for k,v in expected.items())
    if type(expected)is list:
        return len(expected)==len(actual)and all(_same(a,b)for a,b in zip(expected,actual))
    return expected==actual


def _decode_zstd(source,decoder):
    # Anonymous0600 input avoids pipe deadlock and never reopens a possibly
    # changed source path. Limit output before allocating the entire expansion.
    with tempfile.TemporaryFile(mode="w+b")as input_file:
        input_file.write(source);input_file.seek(0)
        process=subprocess.Popen([decoder,"-dcq"],stdin=input_file,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        expired=threading.Event()
        def timeout():
            expired.set()
            try:process.kill()
            except OSError:pass
        timer=threading.Timer(30,timeout);timer.daemon=True;timer.start()
        try:
            decoded=process.stdout.read(MAX_DECODED_BYTES+1)
            if len(decoded)>MAX_DECODED_BYTES:
                raise PrivateFixtureError("private decoded source bound")
            process.wait(timeout=1)
            if expired.is_set()or process.returncode:
                raise PrivateFixtureError("private source decoding")
            return decoded
        finally:
            timer.cancel()
            if process.poll()is None:
                process.kill()
            process.wait()
            process.stdout.close()


def _sample_words(seed):
    stream=_Stream(seed,b"tiny792-private-W0-v1")
    result=[]
    for row in _LAYOUT:
        for _ in range(row["words"]):
            if "norm" in row["name"]:
                result.append(_word(1.0))
            else:
                value=int.from_bytes(stream.read(3),"little")-(1<<23)
                # A signed24-bit integer and its power-of-two rescale are exact
                # in binary32. Every coordinate is finite and plausibly small.
                result.append(_word(math.ldexp(value,-28)))
    return result


def _octal(raw):
    from .dataset import octal_encode
    return list(octal_encode(raw))


def _offsets(tokens):
    from .dataset_s8 import select_window_offsets
    try:
        return list(select_window_offsets(tokens))
    except Exception:
        raise PrivateFixtureError("private two-window preparation domain") from None


def _source_records(source_path, expected_source_sha256, expected_decoded_sha256, source_metadata):
    _hex(expected_source_sha256,64)
    if expected_decoded_sha256 is not None:
        _hex(expected_decoded_sha256,64)
    try:
        fd=os.open(os.fspath(source_path),os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        with os.fdopen(fd,"rb")as file:
            info=os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_SOURCE_BYTES:
                raise PrivateFixtureError("private source size or type")
            source=file.read(MAX_SOURCE_BYTES+1)
        if len(source)>MAX_SOURCE_BYTES or hashlib.sha256(source).hexdigest()!=expected_source_sha256:
            raise PrivateFixtureError("private source integrity")
        compressed=source.startswith(b"\x28\xb5\x2f\xfd")
        if compressed:
            decoder=shutil.which("zstd")
            if decoder is None:
                raise PrivateFixtureError("private source decoder unavailable")
            decoded=_decode_zstd(source,decoder)
        else:
            decoded=source
        if not 0 < len(decoded) <= MAX_DECODED_BYTES:
            raise PrivateFixtureError("private decoded source bound")
        decoded_hash=hashlib.sha256(decoded).hexdigest()
        if expected_decoded_sha256 is not None and decoded_hash!=expected_decoded_sha256:
            raise PrivateFixtureError("private decoded source integrity")
        records=[];offset=0
        for index,line in enumerate(decoded.splitlines(keepends=True)):
            obj=_loads(line)
            _fields(obj,("text",))
            if type(obj["text"]) is not str:
                raise PrivateFixtureError("private source text encoding")
            raw=obj["text"].encode("utf-8")
            stripped=obj["text"].strip()
            if stripped and re.fullmatch(r"=+[^\n]*=+",stripped) is None and len(raw)>=64:
                # Leave room for the fixed literal-LF join within6144 symbols.
                prefix=raw[:BYTES_PER_RECORD-1].decode("utf-8",errors="ignore").encode("utf-8")
                records.append({"source_row":index,"source_byte_offset":offset,
                    "source_line_bytes":len(line),"source_line_sha256":hashlib.sha256(line).hexdigest(),"raw":prefix})
            offset+=len(line)
        provenance={"source_metadata":source_metadata,"source_sha256":expected_source_sha256,
            "decoded_sha256":decoded_hash,"source_bytes":len(source),"decoded_bytes":len(decoded),
            "source_codec":"zstd-jsonl"if compressed else"jsonl"}
        return records,provenance
    except PrivateFixtureError:
        raise
    except Exception:
        raise PrivateFixtureError("private source preparation failed") from None


def _make_payload(records,provenance,layout,seed,training_seed,excluded):
    eligible=[r for r in records if r["source_row"]not in excluded]
    if len(eligible)<RECORD_SLOTS:
        raise PrivateFixtureError("private source has insufficient admitted records")
    stream=_Stream(seed,b"tiny792-private-record-selection-v1")
    count=4+stream.below(RECORD_SLOTS-3)
    chosen=[]
    for _ in range(count):
        chosen.append(eligible.pop(stream.below(len(eligible))))
    slots=[]
    for i in range(RECORD_SLOTS):
        if i<count:
            row=chosen[i];raw=row["raw"]
            slots.append({"slot":i,"utf8_length":len(raw),"padded_utf8_hex":raw.hex()+"00"*(BYTES_PER_RECORD-len(raw)),
                "source_row":row["source_row"],"source_byte_offset":row["source_byte_offset"],
                "source_line_bytes":row["source_line_bytes"],"source_line_sha256":row["source_line_sha256"]})
        else:
            slots.append({"slot":i,"utf8_length":0,"padded_utf8_hex":"00"*BYTES_PER_RECORD,
                "source_row":None,"source_byte_offset":None,"source_line_bytes":None,"source_line_sha256":None})
    joined=b"\n".join(r["raw"]for r in chosen)
    tokens=_octal(joined);offsets=_offsets(tokens)
    batches=[]
    for index,offset in enumerate(offsets):
        batch=tokens[offset:offset+8]
        batches.append({"index":index,"token_offset":offset,"tokens":batch,
            "labels":batch[1:]+[0],"loss_mask":[1]*7+[0]})
    zeros=[0]*792
    initial={"masters":_tensor("f32",_sample_words(seed),layout=layout),
        "m":_tensor("f32",zeros),"v":_tensor("f32",zeros),"counters":_tensor("i32",[0,0,0]),
        "lr":_tensor("f32",[_word(.0006)]),"rng":_tensor("u32",[0,training_seed]),
        "loader":{"next_batch":0,"token_offset":0,"epoch":0,"exhausted":False,"window_offsets":offsets}}
    return {"schema":PRIVATE_FIXTURE_SCHEMA,"architecture":public_architecture(),"sampler":deepcopy(_SAMPLER),
        "entropy":{"master_seed_hex":seed.hex(),"training_seed_u32":training_seed},"provenance":provenance,
        "dataset":{"record_count":count,"records":slots,"joined_utf8_length":len(joined),
            "token_count":len(tokens),"padded_tokens":tokens+[0]*(MAX_OCTAL_SYMBOLS-len(tokens)),"window_offsets":offsets},
        "batches":batches,"initial_state":initial}


def _pairs(items):
    result={}
    for key,value in items:
        if key in result:
            raise PrivateFixtureError("duplicate private JSON field")
        result[key]=value
    return result


def _reject_number(_value):
    raise PrivateFixtureError("private JSON number encoding")


def _loads(raw):
    try:
        if type(raw)is not bytes or len(raw)>MAX_PRIVATE_JSON_BYTES:
            raise PrivateFixtureError("private JSON size")
        return json.loads(raw.decode("utf-8"),object_pairs_hook=_pairs,parse_float=_reject_number,parse_constant=_reject_number)
    except PrivateFixtureError:
        raise
    except Exception:
        raise PrivateFixtureError("private JSON encoding") from None


def validate_private_fixture(payload):
    """Host-side self-consistency only, never a private membership proof."""
    try:
        validate_private_fixture_envelope(payload)
        if payload["sampler"]!=_SAMPLER:
            raise PrivateFixtureError("private sampler policy")
        entropy=payload["entropy"];_fields(entropy,("master_seed_hex","training_seed_u32"))
        seed=bytes.fromhex(_hex(entropy["master_seed_hex"],64));training_seed=_uint(entropy["training_seed_u32"],0xffffffff)
        provenance=payload["provenance"]
        _fields(provenance,("source_metadata","source_sha256","decoded_sha256","source_bytes","decoded_bytes","source_codec"))
        _fields(provenance["source_metadata"],("repository","revision","shard"))
        if any(type(v)is not str or len(v)>2048 for v in provenance["source_metadata"].values()):
            raise PrivateFixtureError("private source metadata")
        for name in ("source_sha256","decoded_sha256"):_hex(provenance[name],64)
        if provenance["source_codec"]not in("jsonl","zstd-jsonl"):
            raise PrivateFixtureError("private source codec")
        if not 0<_uint(provenance["source_bytes"],MAX_SOURCE_BYTES) or not 0<_uint(provenance["decoded_bytes"],MAX_DECODED_BYTES):
            raise PrivateFixtureError("private source size")
        data=payload["dataset"];_fields(data,("record_count","records","joined_utf8_length","token_count","padded_tokens","window_offsets"))
        count=_uint(data["record_count"],RECORD_SLOTS)
        if count<4 or type(data["records"])is not list or len(data["records"])!=RECORD_SLOTS:
            raise PrivateFixtureError("private record count")
        records=[];seen=set()
        for i,row in enumerate(data["records"]):
            _fields(row,("slot","utf8_length","padded_utf8_hex","source_row","source_byte_offset","source_line_bytes","source_line_sha256"))
            if type(row["slot"])is not int or row["slot"]!=i:
                raise PrivateFixtureError("private record slot")
            length=_uint(row["utf8_length"],BYTES_PER_RECORD-1)
            raw=bytes.fromhex(_hex(row["padded_utf8_hex"],BYTES_PER_RECORD*2))
            if any(raw[length:]):raise PrivateFixtureError("private record padding")
            if i<count:
                if length<64:raise PrivateFixtureError("private record length")
                raw[:length].decode("utf-8",errors="strict")
                source_row=_uint(row["source_row"],1<<32)
                if source_row in seen:raise PrivateFixtureError("private source record repetition")
                seen.add(source_row)
                position=_uint(row["source_byte_offset"],MAX_DECODED_BYTES)
                line_size=_uint(row["source_line_bytes"],MAX_DECODED_BYTES)
                if not line_size or position+line_size>provenance["decoded_bytes"]:raise PrivateFixtureError("private source line size")
                _hex(row["source_line_sha256"],64)
                records.append(raw[:length])
            elif length or any(row[k]is not None for k in("source_row","source_byte_offset","source_line_bytes","source_line_sha256")):
                raise PrivateFixtureError("private unused slot")
        joined=b"\n".join(records);tokens=_octal(joined)
        if type(data["joined_utf8_length"])is not int or data["joined_utf8_length"]!=len(joined):raise PrivateFixtureError("private stream length")
        if type(data["token_count"])is not int or data["token_count"]!=len(tokens):raise PrivateFixtureError("private token count")
        if type(data["padded_tokens"])is not list or len(data["padded_tokens"])!=MAX_OCTAL_SYMBOLS or any(type(x)is not int or not 0<=x<8 for x in data["padded_tokens"]):
            raise PrivateFixtureError("private token buffer")
        if data["padded_tokens"]!=tokens+[0]*(MAX_OCTAL_SYMBOLS-len(tokens)):
            raise PrivateFixtureError("private tokenization or padding")
        offsets=_offsets(tokens)
        if data["window_offsets"]!=offsets or any(type(x)is not int for x in data["window_offsets"]):raise PrivateFixtureError("private batch schedule")
        expected_batches=[]
        for i,offset in enumerate(offsets):
            batch=tokens[offset:offset+8]
            expected_batches.append({"index":i,"token_offset":offset,"tokens":batch,"labels":batch[1:]+[0],"loss_mask":[1]*7+[0]})
        # Explicit type checks prevent bools comparing equal to integer tokens.
        if type(payload["batches"])is not list or len(payload["batches"])!=2:raise PrivateFixtureError("private batch count")
        for batch in payload["batches"]:
            _fields(batch,("index","token_offset","tokens","labels","loss_mask"))
            if any(type(batch[k])is not int for k in("index","token_offset"))or any(type(batch[k])is not list or any(type(x)is not int for x in batch[k])for k in("tokens","labels","loss_mask")):
                raise PrivateFixtureError("private batch integer encoding")
        if payload["batches"]!=expected_batches:raise PrivateFixtureError("private batch content or labels")
        state=payload["initial_state"];_fields(state,("masters","m","v","counters","lr","rng","loader"))
        expected={"masters":("f32",792),"m":("f32",792),"v":("f32",792),"counters":("i32",3),"lr":("f32",1),"rng":("u32",2)}
        words={}
        for name,(dtype,n)in expected.items():
            tensor=state[name];_fields(tensor,("dtype","shape","words_hex","layout")if name=="masters"else("dtype","shape","words_hex"))
            if tensor["dtype"]!=dtype or type(tensor["shape"])is not list or len(tensor["shape"])!=1 or type(tensor["shape"][0])is not int or tensor["shape"]!=[n] or type(tensor["words_hex"])is not list or len(tensor["words_hex"])!=n:
                raise PrivateFixtureError("private tensor layout")
            words[name]=[int(_hex(x,8),16)for x in tensor["words_hex"]]
            if dtype=="f32"and any(x&0x7f800000==0x7f800000 for x in words[name]):raise PrivateFixtureError("private finite FP32 domain")
        _layout(state["masters"]["layout"])
        if words["masters"]!=_sample_words(seed)or words["m"]!=[0]*792 or words["v"]!=[0]*792 or words["counters"]!=[0]*3 or words["lr"]!=[_word(.0006)]or words["rng"]!=[0,training_seed]:
            raise PrivateFixtureError("private initial state conditions")
        if not _same({"next_batch":0,"token_offset":0,"epoch":0,"exhausted":False,"window_offsets":offsets},state["loader"]):
            raise PrivateFixtureError("private initial loader")
        return deepcopy(payload)
    except PrivateFixtureError:
        raise
    except Exception:
        raise PrivateFixtureError("private fixture validation failed") from None


def _absolute_path(path):
    path=Path(path)
    if not path.is_absolute()or".."in path.parts:
        raise PrivateFixtureError("private directory must be absolute")
    return path


def _directory_policy(fd,*,private=False):
    info=os.fstat(fd)
    mode=stat.S_IMODE(info.st_mode)
    if not stat.S_ISDIR(info.st_mode)or info.st_uid not in(0,os.getuid()):
        raise PrivateFixtureError("private ancestor owner or type")
    if mode&0o022 and not mode&stat.S_ISVTX:
        raise PrivateFixtureError("private ancestor is writable by others")
    if private and(info.st_uid!=os.getuid()or mode!=0o700):
        raise PrivateFixtureError("private directory owner or permissions")
    try:
        os.stat(".git",dir_fd=fd,follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        raise PrivateFixtureError("private directory must be outside Git")


def _open_directory(path,*,private=False):
    path=_absolute_path(path)
    fd=os.open(path.anchor,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        _directory_policy(fd)
        for part in path.parts[1:]:
            next_fd=os.open(part,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=fd)
            os.close(fd);fd=next_fd
            _directory_policy(fd)
        _directory_policy(fd,private=private)
        result=fd;fd=None
        return result
    finally:
        if fd is not None:os.close(fd)


def _load_directory_fd(vault_fd):
    _directory_policy(vault_fd,private=True)
    fd=os.open(FILE_NAME,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=vault_fd)
    with os.fdopen(fd,"rb")as file:
        info=os.fstat(file.fileno())
        if(not stat.S_ISREG(info.st_mode)or info.st_uid!=os.getuid()or stat.S_IMODE(info.st_mode)!=0o600
                or info.st_nlink!=1 or not 0<info.st_size<=MAX_PRIVATE_JSON_BYTES):
            raise PrivateFixtureError("private fixture file owner permissions links or size")
        raw=file.read(MAX_PRIVATE_JSON_BYTES+1)
        if len(raw)!=info.st_size:
            raise PrivateFixtureError("private fixture file changed during reading")
    return ProverOnlyFixture(_loads(raw))


def create_private_fixture(vault_path,source_shard,*,layout,expected_source_sha256,
                           expected_decoded_sha256=None,source_metadata=None,excluded_source_rows=()):
    """Create once outside Git. Return fixed preparation status, never values."""
    created=False;parent_fd=None;vault_fd=None;vault=None;owned_files=[]
    try:
        layout=_layout(layout)
        vault=_absolute_path(vault_path)
        parent_fd=_open_directory(vault.parent)
        try:
            os.stat(vault.name,dir_fd=parent_fd,follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise PrivateFixtureError("private fixture destination already exists")
        metadata={"repository":"","revision":"","shard":""}if source_metadata is None else deepcopy(source_metadata)
        _fields(metadata,("repository","revision","shard"))
        if any(type(v)is not str or len(v)>2048 for v in metadata.values()):raise PrivateFixtureError("private source metadata")
        if type(excluded_source_rows)not in(tuple,list)or any(type(i)is not int or i<0 for i in excluded_source_rows):raise PrivateFixtureError("private excluded source rows")
        records,provenance=_source_records(source_shard,expected_source_sha256,expected_decoded_sha256,metadata)
        seed=os.urandom(32);training_seed=int.from_bytes(os.urandom(4),"little")
        payload=validate_private_fixture(_make_payload(records,provenance,layout,seed,training_seed,set(excluded_source_rows)))
        encoded=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")
        if len(encoded)>MAX_PRIVATE_JSON_BYTES:raise PrivateFixtureError("private fixture serialized bound")
        os.mkdir(vault.name,0o700,dir_fd=parent_fd);created=True
        vault_fd=os.open(vault.name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=parent_fd)
        _directory_policy(vault_fd,private=True)
        fd=os.open(_PENDING_FILE_NAME,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=vault_fd)
        owned_files.append(_PENDING_FILE_NAME)
        with os.fdopen(fd,"wb")as file:
            file.write(encoded);file.flush();os.fsync(file.fileno())
        # Exclusive hard-link publication is atomic and cannot replace an
        # existing final name. Remove the temporary alias before strict load.
        os.link(_PENDING_FILE_NAME,FILE_NAME,src_dir_fd=vault_fd,dst_dir_fd=vault_fd,follow_symlinks=False)
        owned_files.append(FILE_NAME)
        os.unlink(_PENDING_FILE_NAME,dir_fd=vault_fd);owned_files.remove(_PENDING_FILE_NAME)
        os.fsync(vault_fd)
        _load_directory_fd(vault_fd)
        os.fsync(parent_fd)
        return public_preparation_status()
    except PrivateFixtureError:
        if created and vault is not None:
            try:
                if vault_fd is not None:
                    for name in owned_files:os.unlink(name,dir_fd=vault_fd)
                os.rmdir(vault.name,dir_fd=parent_fd)
            except OSError:pass
        raise
    except Exception:
        if created and vault is not None:
            try:
                if vault_fd is not None:
                    for name in owned_files:os.unlink(name,dir_fd=vault_fd)
                os.rmdir(vault.name,dir_fd=parent_fd)
            except OSError:pass
        raise PrivateFixtureError("private fixture preparation failed") from None
    finally:
        if vault_fd is not None:os.close(vault_fd)
        if parent_fd is not None:os.close(parent_fd)


def load_private_fixture(vault_path):
    vault_fd=None
    try:
        vault_fd=_open_directory(vault_path,private=True)
        return _load_directory_fd(vault_fd)
    except PrivateFixtureError:
        raise
    except Exception:
        raise PrivateFixtureError("private fixture loading failed") from None
    finally:
        if vault_fd is not None:os.close(vault_fd)


def hydrate_model(template_model,fixture):
    """Replace array inputs only; retain the original reference model tree."""
    try:
        if type(fixture)is not ProverOnlyFixture:raise PrivateFixtureError("prover-only fixture required")
        import jax
        import jax.numpy as jnp
        import numpy as np
        from .reference import parameter_layout
        leaves,tree,layout=parameter_layout(template_model)
        _layout(layout)
        payload=validate_private_fixture(fixture._payload)
        words=payload["initial_state"]["masters"]["words_hex"]
        flat=np.asarray([int(x,16)for x in words],dtype=np.uint32).view(np.float32)
        replacement=[jnp.asarray(flat[row["offset"]:row["offset"]+row["words"]].reshape(row["shape"]),dtype=jnp.float32)for row in layout]
        model=jax.tree_util.tree_unflatten(tree,replacement)
        if parameter_layout(model)[2]!=layout:raise PrivateFixtureError("private model layout changed")
        return model
    except PrivateFixtureError:
        raise
    except Exception:
        raise PrivateFixtureError("private model preparation failed") from None


_LAYOUT = [
  {
    "name": ".transformer.layers.stacked.self_attn.q_proj.weight[<flat index 0>]",
    "shape": [
      1,
      1,
      1,
      8,
      8
    ],
    "offset": 0,
    "words": 64
  },
  {
    "name": ".transformer.layers.stacked.self_attn.k_proj.weight[<flat index 0>]",
    "shape": [
      1,
      1,
      8,
      8
    ],
    "offset": 64,
    "words": 64
  },
  {
    "name": ".transformer.layers.stacked.self_attn.v_proj.weight[<flat index 0>]",
    "shape": [
      1,
      1,
      8,
      8
    ],
    "offset": 128,
    "words": 64
  },
  {
    "name": ".transformer.layers.stacked.self_attn.o_proj.weight[<flat index 0>]",
    "shape": [
      1,
      8,
      1,
      8
    ],
    "offset": 192,
    "words": 64
  },
  {
    "name": ".transformer.layers.stacked.mlp.gate_proj.weight[<flat index 0>]",
    "shape": [
      1,
      16,
      8
    ],
    "offset": 256,
    "words": 128
  },
  {
    "name": ".transformer.layers.stacked.mlp.up_proj.weight[<flat index 0>]",
    "shape": [
      1,
      16,
      8
    ],
    "offset": 384,
    "words": 128
  },
  {
    "name": ".transformer.layers.stacked.mlp.down_proj.weight[<flat index 0>]",
    "shape": [
      1,
      8,
      16
    ],
    "offset": 512,
    "words": 128
  },
  {
    "name": ".transformer.layers.stacked.input_layernorm.weight[<flat index 0>]",
    "shape": [
      1,
      8
    ],
    "offset": 640,
    "words": 8
  },
  {
    "name": ".transformer.layers.stacked.post_attention_layernorm.weight[<flat index 0>]",
    "shape": [
      1,
      8
    ],
    "offset": 648,
    "words": 8
  },
  {
    "name": ".transformer.norm.weight[<flat index 0>]",
    "shape": [
      8
    ],
    "offset": 656,
    "words": 8
  },
  {
    "name": ".embeddings.token_embeddings.weight[<flat index 0>]",
    "shape": [
      8,
      8
    ],
    "offset": 664,
    "words": 64
  },
  {
    "name": ".lm_head.weight[<flat index 0>]",
    "shape": [
      8,
      8
    ],
    "offset": 728,
    "words": 64
  }
]
