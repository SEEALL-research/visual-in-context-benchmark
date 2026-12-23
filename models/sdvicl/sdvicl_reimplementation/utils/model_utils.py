from pathlib import Path

import torch
from diffusers import DDIMScheduler

from models.sdvicl.sdvicl_reimplementation.models.stable_diffusion import CrossImageAttentionStableDiffusionPipeline

def get_stable_diffusion_model(path_to_weight_folder) -> CrossImageAttentionStableDiffusionPipeline:
    path_to_weight_folder = Path(path_to_weight_folder).expanduser().resolve()
    print("Loading Stable Diffusion model to {}...".format(path_to_weight_folder))
    device = torch.device(f'cuda') if torch.cuda.is_available() else torch.device('cpu')
    pipe = CrossImageAttentionStableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5",
                                                                      safety_checker=None, cache_dir=path_to_weight_folder).to(device)
    pipe.scheduler = DDIMScheduler.from_config("runwayml/stable-diffusion-v1-5", subfolder="scheduler", cache_dir=path_to_weight_folder)
    print("Done.")
    return pipe
