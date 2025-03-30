from transformers import AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model

def setup_lora(model, rank=64):
    lora_config = LoraConfig(
        r=rank,
        target_modules=["q_proj", "v_proj"],
    )
    return get_peft_model(model, lora_config)

def finetune(model_name, dataset_path):
    # Carica modello e dataset
    model = AutoModelForCausalLM.from_pretrained(model_name, load_in_4bit=True)
    model = setup_lora(model)
    
    # Configura training (semplificato)
    training_args = TrainingArguments(
        output_dir="./output",
        per_device_train_batch_size=4,
        gradient_checkpointing=True,
    )
    # ... addestramento con datasets