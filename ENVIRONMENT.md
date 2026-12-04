# Reference execution environment

- OS/kernel: Linux 5.4.250-2-velinux1u1-amd64 (x86_64)
- Python: 3.12.1
- CPU: Intel Xeon Platinum 8362 at 2.80 GHz
- System memory: 935 GiB
- GPU: NVIDIA A100-SXM4-80GB (81920 MiB)
- NVIDIA driver: 535.129.03
- PyTorch build: 2.5.1+cu121
- CUDA runtime reported by PyTorch: 12.1

`requirements.txt` pins the Python package versions used for the formal runs.
Install the general dependencies first, then force the exact CUDA 12.1 PyTorch
wheel used by the experiments:

```bash
python -m pip install -r requirements.txt
python -m pip install --force-reinstall --no-deps torch==2.5.1   --index-url https://download.pytorch.org/whl/cu121
```

The second command is required because the `+cu121` wheel is distributed from
PyTorch's platform-specific package index rather than the default Python index.
