from gpu_selector import explain_selection, recommend_models, max_context_tokens
for model, quant, ctx in [("nova-3b","fp16",4096),("nova-7b","fp16",4096),
                          ("nova-7b","int8",4096),("nova-13b","fp16",8192),("nova-34b","fp16",4096)]:
    e=explain_selection(model,quant,ctx); print(model,quant,ctx,"->",e["selected_gpu"],f"({e['estimated_gb']} GB est.)")
print("L4 can host (fp16, 4k):", recommend_models("L4"))
print("T4 + nova-3b max context:", max_context_tokens("T4","nova-3b"))
assert explain_selection("nova-7b")["selected_gpu"]=="L4"
print("demo ok (fictional profiles, offline)")
