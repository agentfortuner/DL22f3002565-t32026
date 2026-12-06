# Export the exact selected pipeline for Hugging Face Spaces.
# Run this AFTER Cell 87 has selected selected_models and pp_config.

import os
import json
import torch

DEPLOY_DIR = "/kaggle/working/deployment_artifacts"
os.makedirs(DEPLOY_DIR, exist_ok=True)

model_registry = {
    "U-Net": model,
    "ResNet34-HR": resnet_model,
}
if MIT_OK:
    model_registry["MiT-B4"] = mit_model

saved_models = []
for index, (net, weight) in enumerate(selected_models):
    model_name = next(
        name for name, registered_model in model_registry.items()
        if registered_model is net
    )
    checkpoint_name = f"model_{index}_{model_name.replace('-', '_').replace(' ', '_')}.pth"
    checkpoint_path = os.path.join(DEPLOY_DIR, checkpoint_name)

    torch.save(
        {key: value.detach().cpu() for key, value in net.state_dict().items()},
        checkpoint_path
    )

    saved_models.append({
        "name": model_name,
        "weight": float(weight),
        "checkpoint": checkpoint_name
    })

deployment_config = {
    "selected_name": selected_name,
    "models": saved_models,
    "classes": list(classes),
    "post_processing": pp_config,
    "image_height": IMAGE_HEIGHT,
    "image_width": IMAGE_WIDTH
}

with open(os.path.join(DEPLOY_DIR, "config.json"), "w") as f:
    json.dump(deployment_config, f, indent=2)

print("Exported deployment artifacts:")
for filename in sorted(os.listdir(DEPLOY_DIR)):
    print(filename)
