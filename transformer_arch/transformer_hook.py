import torch
import logging
import json
import os
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create logs directory
os.makedirs("logs", exist_ok=True)

class ModelHook:
    def __init__(self, model_name, log_dir="logs"):
        self.model_name = model_name
        self.log_dir = log_dir
        self.hooks = []
        self.module_logs = {}
        
        # Create timestamped log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(log_dir, f"{model_name}_{timestamp}.jsonl")
        
    def _create_hook_fn(self, module_name):
        def hook_fn(module, input, output):
            # Extract input shapes
            input_shapes = []
            if isinstance(input, tuple):
                for inp in input:
                    if torch.is_tensor(inp):
                        input_shapes.append(list(inp.shape))
                    else:
                        input_shapes.append(str(type(inp)))
            elif torch.is_tensor(input):
                input_shapes.append(list(input.shape))
            else:
                input_shapes.append(str(type(input)))
                
            # Extract output shapes
            output_shapes = []
            if isinstance(output, tuple):
                for out in output:
                    if torch.is_tensor(out):
                        output_shapes.append(list(out.shape))
                    else:
                        output_shapes.append(str(type(out)))
            elif torch.is_tensor(output):
                output_shapes.append(list(output.shape))
            else:
                output_shapes.append(str(type(output)))
            
            # Log the data
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "module_name": module_name,
                "module_type": type(module).__name__,
                "input_shapes": input_shapes,
                "output_shapes": output_shapes
            }
            
            # Write to log file
            with open(self.log_file, "a") as f:
                f.write(json.dumps(log_entry) + "\n")
                
        return hook_fn
    
    def register_hooks(self, model):
        """Register hooks for all modules in the model"""
        for name, module in model.named_modules():
            if name:  # Skip the root module
                hook = module.register_forward_hook(self._create_hook_fn(name))
                self.hooks.append(hook)
                logger.info(f"Registered hook for module: {name}")
    
    def remove_hooks(self):
        """Remove all registered hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        logger.info("All hooks removed")

# Load model and tokenizer
model_name = "Qwen2.5-0.5B"
model_path = "/home/yyx/RL/models/Qwen2.5-0.5B"

logger.info(f"Loading model: {model_name}")
model = AutoModelForCausalLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Create and register hooks
hook_system = ModelHook(model_name)
hook_system.register_hooks(model)

logger.info("Model loaded and hooks registered successfully")
logger.info(f"Logs will be written to: {hook_system.log_file}")

# Test the model with a simple input
if __name__ == "__main__":
    test_input = "Hello, how are you?"
    inputs = tokenizer(test_input, return_tensors="pt")
    
    logger.info(f"Testing with input: {test_input}")
    logger.info(f"Input shape: {inputs['input_ids'].shape}")
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    logger.info(f"Output shape: {outputs.logits.shape}")
    logger.info("Test completed. Check the log file for detailed module traces.")
