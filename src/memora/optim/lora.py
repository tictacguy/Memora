from peft import LoraConfig, get_peft_model

def apply_lora(model, r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]):
    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    return get_peft_model(model, config)