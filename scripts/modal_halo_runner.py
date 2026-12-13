"""Optional Modal competition runner for 1, 2, or 8 H200 GPUs.

Supply the script and input bundles in /runs. The runner persists progress
every 60 seconds and reuses model weights from /hf_cache.
"""

import modal

app = modal.App("halo-verify-runner")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0", add_python=None)
runs_vol = modal.Volume.from_name("halo-verify", create_if_missing=True)
hf_vol = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)


def _run_script(script_path: str) -> dict:
    import logging
    import os
    import subprocess
    import threading
    import time

    logger = logging.getLogger(__name__)
    runs_vol.reload()
    hf_vol.reload()

    # Halo's tests/common/ports.py requires ip_local_port_range floor >= 32768 (Modal defaults to 16000).
    subprocess.run(["sysctl", "-w", "net.ipv4.ip_local_port_range=32768 60999"], check=True)

    # Point /tmp/hf_cache to persistent /hf_cache via symlink so existing scripts reuse cached weights!
    if os.path.islink("/tmp/hf_cache"):
        os.unlink("/tmp/hf_cache")
    elif os.path.exists("/tmp/hf_cache"):
        import shutil

        shutil.rmtree("/tmp/hf_cache")
    os.symlink("/hf_cache", "/tmp/hf_cache")

    stop_evt = threading.Event()

    def _periodic_commit():
        while not stop_evt.wait(60.0):
            try:
                runs_vol.commit()
            except Exception:
                logger.exception("Could not save intermediate run progress")

    t = threading.Thread(target=_periodic_commit, daemon=True)
    t.start()
    t0 = time.time()
    try:
        proc = subprocess.run(["bash", script_path], check=False)
        rc = int(proc.returncode)
    finally:
        stop_evt.set()
        t.join(timeout=5.0)
        runs_vol.commit()
        try:
            hf_vol.commit()
        except Exception:
            logger.exception("Could not persist the model cache")
    return {"script": str(script_path), "returncode": rc, "elapsed_s": round(time.time() - t0, 1)}


@app.function(
    image=image,
    gpu="H200:1",
    cpu=16,
    memory=131072,
    timeout=21600,
    volumes={"/runs": runs_vol, "/hf_cache": hf_vol},
)
def run_h200x1(script_path: str) -> dict:
    return _run_script(script_path)


@app.function(
    image=image,
    gpu="H200:2",
    cpu=32,
    memory=262144,
    timeout=21600,
    volumes={"/runs": runs_vol, "/hf_cache": hf_vol},
)
def run_h200x2(script_path: str) -> dict:
    return _run_script(script_path)


@app.function(
    image=image,
    gpu="H200:8",
    cpu=64,
    memory=524288,
    timeout=21600,
    volumes={"/runs": runs_vol, "/hf_cache": hf_vol},
)
def run_h200x8(script_path: str) -> dict:
    return _run_script(script_path)


@app.local_entrypoint()
def main(gpus: int = 1, script: str = "/runs/verify_h200.sh"):
    if gpus == 1:
        res = run_h200x1.remote(script)
    elif gpus == 2:
        res = run_h200x2.remote(script)
    elif gpus == 8:
        res = run_h200x8.remote(script)
    else:
        raise ValueError(f"Unsupported gpus={gpus}; expected 1, 2, or 8")
    print("MODAL_RUN_DONE:", res)
