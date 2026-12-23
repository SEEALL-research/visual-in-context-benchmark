from pathlib import Path
from typing import Tuple
from xml.parsers.expat import model

import numpy as np
import torch
from PIL import Image

from models.sdvicl.sdvicl_reimplementation.appearance_transfer_model import AppearanceTransferModel
from models.sdvicl.sdvicl_reimplementation.config import RunConfig
from models.sdvicl.sdvicl_reimplementation.utils import image_utils
from models.sdvicl.sdvicl_reimplementation.utils.image_utils import load_size
from models.sdvicl.sdvicl_reimplementation.utils.ddpm_inversion import invert

import os


def load_latents_or_invert_images(model: AppearanceTransferModel, cfg: RunConfig):    
    if cfg.load_latents:
        query_latents_storage_path = cfg.latents_path / f"{cfg.query_image_path.stem}.pt"
        query_noise_storage_path = cfg.latents_path / f"{cfg.query_image_path.stem}_ddpm_noise.pt" 

        latents_query = torch.load(query_latents_storage_path)
        latents_query = latents_query.to("cuda")
        noise_query = torch.load(query_noise_storage_path)
        noise_query = noise_query.to("cuda")

        latents_context = []
        noise_context = []
        for image_path in sorted(os.listdir(cfg.context_pairs_image_folder_path)):
            if image_path.endswith(('context_in.png', 'context_in.jpg', 'context_in.jpeg')):
                context_in_path = cfg.context_pairs_image_folder_path / image_path
                context_out_path = cfg.context_pairs_image_folder_path / image_path.replace('context_in', 'context_out')

                context_in_latents_storage_path = cfg.latents_path / f"{context_in_path.stem}.pt"
                context_in_noise_storage_path = cfg.latents_path / f"{context_in_path.stem}_ddpm_noise.pt"

                context_out_latents_storage_path = cfg.latents_path / f"{context_out_path.stem}.pt"
                context_out_noise_storage_path = cfg.latents_path / f"{context_out_path.stem}_ddpm_noise.pt"

                context_in_latents = torch.load(context_in_latents_storage_path)
                context_in_latents = context_in_latents.to("cuda")

                context_in_noise = torch.load(context_in_noise_storage_path)
                context_in_noise = context_in_noise.to("cuda")

                context_out_latents = torch.load(context_out_latents_storage_path)
                context_out_latents = context_out_latents.to("cuda")

                context_out_noise = torch.load(context_out_noise_storage_path)
                context_out_noise = context_out_noise.to("cuda")

                latents_context.append((context_in_latents, context_out_latents))
                noise_context.append((context_in_noise, context_out_noise))
    else:
        image_query = load_size(cfg.query_image_path)

        context_image_pairs = []
        context_image_paths = []
        for image_path in sorted(os.listdir(cfg.context_pairs_image_folder_path)):
            if image_path.endswith(('context_in.png', 'context_in.jpg', 'context_in.jpeg')):
                context_in_path = cfg.context_pairs_image_folder_path / image_path
                context_out_path = cfg.context_pairs_image_folder_path / image_path.replace('context_in', 'context_out')
                context_image_paths.append((context_in_path, context_out_path))
                
                context_in_latents_storage_path = cfg.latents_path / f"{context_in_path.stem}.pt"
                context_in_noise_storage_path = cfg.latents_path / f"{context_in_path.stem}_ddpm_noise.pt"

                context_out_latents_storage_path = cfg.latents_path / f"{context_out_path.stem}.pt"
                context_out_noise_storage_path = cfg.latents_path / f"{context_out_path.stem}_ddpm_noise.pt"

                context_image_pairs.append((load_size(context_in_path), load_size(context_out_path)))

        model.enable_edit = False  # Deactivate the cross-image attention layers
        latents_query, latents_context, noise_query, noise_context = invert_images(query_image=image_query,
                                                                             context_image_pairs=context_image_pairs,
                                                                             sd_model=model.pipe,
                                                                             cfg=cfg, query_path=cfg.query_image_path, 
                                                                             context_paths=context_image_paths)
        model.enable_edit = True
    return latents_query, latents_context, noise_query, noise_context


def load_latents(app_latent_save_path: Path, struct_latent_save_path: Path) -> Tuple[torch.Tensor, torch.Tensor]:

    latents_app = torch.load(app_latent_save_path)
    latents_struct = torch.load(struct_latent_save_path)
    if type(latents_struct) == list:
        latents_app = [l.to("cuda") for l in latents_app]
        latents_struct = [l.to("cuda") for l in latents_struct]
    else:
        latents_app = latents_app.to("cuda")
        latents_struct = latents_struct.to("cuda")
    return latents_app, latents_struct


def load_noise(app_latent_save_path: Path, struct_latent_save_path: Path) -> Tuple[torch.Tensor, torch.Tensor]:
    latents_app = torch.load(app_latent_save_path.parent / (app_latent_save_path.stem + "_ddpm_noise.pt"))
    latents_struct = torch.load(struct_latent_save_path.parent / (struct_latent_save_path.stem + "_ddpm_noise.pt"))
    latents_app = latents_app.to("cuda")
    latents_struct = latents_struct.to("cuda")
    return latents_app, latents_struct


def invert_images(sd_model: AppearanceTransferModel, query_image: Image.Image, context_image_pairs: list, cfg: RunConfig, query_path: Path, context_paths: list):
    query_image = torch.from_numpy(np.array(query_image)).float() / 127.5 - 1.0
    zs_query, latents_query = invert(x0=query_image.permute(2, 0, 1).unsqueeze(0).to('cuda'),
                                 pipe=sd_model,
                                 prompt_src="",
                                 num_diffusion_steps=cfg.num_timesteps,
                                 cfg_scale_src=3.5)

    torch.save(latents_query, cfg.latents_path / f"{query_path.stem}.pt")
    torch.save(zs_query, cfg.latents_path / f"{query_path.stem}_ddpm_noise.pt")

    zs_context, latents_context = [], []
    for i, (_context_in, _context_out) in enumerate(context_image_pairs):
        context_in = torch.from_numpy(np.array(_context_in)).float() / 127.5 - 1.0
        context_out = torch.from_numpy(np.array(_context_out)).float() / 127.5 - 1.0

        zs_context_in, latents_context_in = invert(x0=context_in.permute(2, 0, 1).unsqueeze(0).to('cuda'),
                                            pipe=sd_model,
                                            prompt_src="",
                                            num_diffusion_steps=cfg.num_timesteps,
                                            cfg_scale_src=3.5)
        zs_context_out, latents_context_out = invert(x0=context_out.permute(2, 0, 1).unsqueeze(0).to('cuda'),
                                            pipe=sd_model,
                                            prompt_src="",
                                            num_diffusion_steps=cfg.num_timesteps,
                                            cfg_scale_src=3.5)
        zs_context.append((zs_context_in, zs_context_out))
        latents_context.append((latents_context_in, latents_context_out))
        
        torch.save(latents_context_in, cfg.latents_path / f"{context_paths[i][0].stem}.pt")
        torch.save(zs_context_in, cfg.latents_path / f"{context_paths[i][0].stem}_ddpm_noise.pt")
        
        torch.save(latents_context_out, cfg.latents_path / f"{context_paths[i][1].stem}.pt")
        torch.save(zs_context_out, cfg.latents_path / f"{context_paths[i][1].stem}_ddpm_noise.pt")

    return latents_query, latents_context, zs_query, zs_context


def get_init_latents_and_noises(model: AppearanceTransferModel, cfg: RunConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    # If we stored all the latents along the diffusion process, select the desired one based on the skip_steps    
    latents_list = [model.latents_query[cfg.skip_steps]]        # Start with the query latent (where the output will be written to)
    init_zs = [model.zs_query[cfg.skip_steps:]]                  # Start with the query noise (where the output noise will be written to)

    for i in range(len(model.latents_context)):
        latents_list.append(model.latents_context[i][cfg.skip_steps])
        init_zs.append(model.zs_context[i][cfg.skip_steps:])

    latents_list.append(model.latents_query[cfg.skip_steps])    # Append the query latent again    
    init_zs.append(model.zs_query[cfg.skip_steps:])              # Append the query noise again

    init_latents = torch.stack(latents_list)
    return init_latents, init_zs
