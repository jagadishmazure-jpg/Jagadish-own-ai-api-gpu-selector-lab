"""Evaluation gate: known sizing scenarios must select the expected GPU."""
from gpu_selector import select_gpu
CASES=[("nova-3b","fp16",4096,"T4"),("nova-7b","fp16",4096,"L4"),("nova-7b","int8",4096,"T4"),
       ("nova-13b","fp16",4096,"A100-40"),("nova-34b","fp16",4096,None),("nova-34b","int4",8192,"A100-40")]
passed=sum(select_gpu(m,q,c)==want for m,q,c,want in CASES)
print(f"gpu-selector gate: {passed}/{len(CASES)} scenarios correct")
raise SystemExit(0 if passed==len(CASES) else 1)
