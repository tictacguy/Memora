def build_image(use_gpu=False, tag="memora-model"):
    """Build Docker container with optional GPU support"""
    cmd = f"docker build -t {tag} ."
    if use_gpu:
        cmd += " --build-arg GPU_ENABLED=true"
    
    import subprocess
    subprocess.run(cmd, shell=True, check=True)