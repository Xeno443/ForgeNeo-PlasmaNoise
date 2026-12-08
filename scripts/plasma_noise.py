"""Plasma Noise - noise image as the starting point of txt2img (Forge Neo).

txt2img: when enabled, the first pass starts from the VAE-encoded noise image
at the given denoising strength (like ComfyUI's noise image -> VAE Encode ->
KSampler with denoise < 1) instead of an empty latent. Hires fix runs as usual
on top. The noise images are appended to the output gallery.

img2img: a button puts a noise image into the img2img input canvas.
"""

import random

import gradio as gr
import torch

from backend import args as backend_args
from modules import devices, script_callbacks, scripts, shared
from modules.processing import StableDiffusionProcessingTxt2Img
from modules.sd_samplers_common import approximation_indexes, images_tensor_to_samples
from modules.ui_components import InputAccordion
from plasma_noise_lib import noise

TITLE = "Plasma Noise"
KEY = "Plasma noise"  # infotext prefix

RANGE_FIELDS = ["value_min", "value_max", "red_min", "red_max", "green_min", "green_max", "blue_min", "blue_max"]
RANGE_LABELS = {f: f.replace("_", " ").capitalize() for f in RANGE_FIELDS}
RANGE_KEYS = {f: f"{KEY} {f.replace('_', ' ')}" for f in RANGE_FIELDS}

DENOISE_DEFAULT = 0.9
STRENGTH_DEFAULT = 1.0
COLOUR_DEFAULT = "#ff0000"


# ---------------------------------------------------------------- settings


def on_ui_settings():
    section = ("plasma_noise", TITLE)
    shared.opts.add_option(
        "plasma_noise_device",
        shared.OptionInfo("GPU", "Device for generating the noise", gr.Radio, {"choices": ["GPU", "CPU"]}, section=section),
    )
    shared.opts.add_option(
        "plasma_noise_no_gallery",
        shared.OptionInfo(False, "Do not append the noise image to the output gallery", section=section),
    )


script_callbacks.on_ui_settings(on_ui_settings)


def noise_device():
    if shared.opts.data.get("plasma_noise_device", "GPU") == "CPU":
        return "cpu"
    dev = devices.get_optimal_device()
    return dev if dev.type != "mps" else "cpu"  # torch.Generator on mps is unreliable


# ---------------------------------------------------- img2img canvas capture

# The img2img input canvas (ForgeCanvas, elem_id "img2img_image") stores its
# image in a hidden LogicalImage "background" textbox created right after the
# canvas HTML block. Outputting a PIL image to it updates the canvas, like
# "Send to img2img" does.
_captured = {"img2img_image_seen": False, "background": None, "width": None, "height": None}


def on_after_component(component, **kwargs):
    elem_id = getattr(component, "elem_id", None)
    if elem_id == "img2img_image":
        _captured["img2img_image_seen"] = True
    elif _captured["img2img_image_seen"] and _captured["background"] is None and "logical_image_background" in (getattr(component, "elem_classes", None) or []):
        _captured["background"] = component
    elif elem_id == "img2img_width":
        _captured["width"] = component
    elif elem_id == "img2img_height":
        _captured["height"] = component


script_callbacks.on_after_component(on_after_component)


def on_before_reload():
    _captured.update(img2img_image_seen=False, background=None, width=None, height=None)


script_callbacks.on_before_reload(on_before_reload)


# ------------------------------------------------------------------ helpers


def make_noise(noise_type, width, height, seed, turbulence, colour, range_values, device):
    ranges = noise.Ranges(**{f: int(v) for f, v in zip(RANGE_FIELDS, range_values)})
    return noise.generate(noise_type, int(width), int(height), seed, ranges=ranges, turbulence=turbulence, colour=noise.parse_colour(colour), device=device)


def _num(d, key, default, cast):
    try:
        return cast(d[key]) if key in d else default
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------------- script


class PlasmaNoiseScript(scripts.Script):
    def title(self):
        return TITLE

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        tab = "img2img" if is_img2img else "txt2img"
        eid = lambda name: f"plasma_noise_{tab}_{name}"

        if is_img2img:
            outer = gr.Accordion(TITLE, open=False, elem_id=eid("accordion"))
        else:
            outer = InputAccordion(False, label=TITLE, elem_id=eid("enabled"))

        with outer:
            with gr.Row():
                noise_type = gr.Dropdown(noise.NOISE_TYPES, value="Plasma", label="Noise type", elem_id=eid("type"))
                denoise = gr.Slider(0.0, 1.0, value=DENOISE_DEFAULT, step=0.01, label="Denoising strength", visible=not is_img2img, elem_id=eid("denoise"), tooltip="How much of the noise image gets replaced. Near 1 = the noise only nudges colours and layout; lower = the result stays closer to the noise.")
                strength = gr.Slider(0.0, 1.0, value=STRENGTH_DEFAULT, step=0.01, label="Noise strength", visible=not is_img2img, elem_id=eid("strength"), tooltip="Multiplies the sampler noise added on top of the noise image (like ComfyUI's Plasma KSampler 'latent_noise'). 1 = normal. Lower lets the noise image steer even at high denoising strength; too low gets smeary. SD1.5/SDXL-type models only; ignored for flow models (Krea, Flux, Qwen, ...).")
                seed = gr.Number(value=-1, precision=0, label="Noise seed", elem_id=eid("seed"), tooltip="-1: txt2img uses each image's own seed, img2img a random one.")
            with gr.Row():
                turbulence = gr.Slider(0.5, 32.0, value=noise.TURBULENCE_DEFAULT, step=0.01, label="Turbulence", elem_id=eid("turbulence"), tooltip="Lower = smoother, larger clouds; higher = more static-like.")
                colour = gr.ColorPicker(value=COLOUR_DEFAULT, label="Colour", visible=False, elem_id=eid("colour"))
            with gr.Accordion("Value / channel ranges (0-255, -1 = unset)", open=False) as ranges_acc:
                range_sliders = []
                for i in range(0, len(RANGE_FIELDS), 2):
                    with gr.Row():
                        for f in RANGE_FIELDS[i : i + 2]:
                            range_sliders.append(gr.Slider(-1, 255, value=-1, step=1, label=RANGE_LABELS[f], elem_id=eid(f)))

            if is_img2img:
                with gr.Row():
                    send = gr.Button("Put noise into img2img input", elem_id=eid("send"))

        def on_type(t):
            flat = t == "Flat colour"
            return gr.update(visible=t == "Plasma"), gr.update(visible=flat), gr.update(visible=not flat)

        noise_type.change(on_type, inputs=[noise_type], outputs=[turbulence, colour, ranges_acc], show_progress=False)

        if is_img2img:
            enabled = gr.State(False)
            self._wire_send(send, noise_type, seed, turbulence, colour, range_sliders)
        else:
            enabled = outer
            self.infotext_fields = [
                (enabled, lambda d: KEY in d),
                (noise_type, lambda d: noise.canonical_type(d[KEY]) if KEY in d else gr.update()),
                (denoise, lambda d: _num(d, f"{KEY} denoise", DENOISE_DEFAULT, float) if KEY in d else gr.update()),
                (seed, lambda d: _num(d, f"{KEY} seed", -1, int) if KEY in d else gr.update()),
                (turbulence, lambda d: _num(d, f"{KEY} turbulence", noise.TURBULENCE_DEFAULT, float) if KEY in d else gr.update()),
                (colour, lambda d: d.get(f"{KEY} colour", COLOUR_DEFAULT) if KEY in d else gr.update()),
            ]
            for f, slider in zip(RANGE_FIELDS, range_sliders):
                self.infotext_fields.append((slider, lambda d, k=RANGE_KEYS[f]: _num(d, k, -1, int) if KEY in d else gr.update()))
            self.infotext_fields.append((strength, lambda d: _num(d, f"{KEY} strength", STRENGTH_DEFAULT, float) if KEY in d else gr.update()))
            self.paste_field_names = [KEY] + [f"{KEY} {n}" for n in ("denoise", "seed", "turbulence", "colour", "strength")] + list(RANGE_KEYS.values())

        # strength last: API callers sending the earlier 14 args keep working
        return [enabled, noise_type, denoise, seed, turbulence, colour, *range_sliders, strength]

    @staticmethod
    def _split(rest):
        """rest = 8 range values [+ noise strength] -> (range_values, strength)"""
        ranges = list(rest[: len(RANGE_FIELDS)])
        strength = float(rest[len(RANGE_FIELDS)]) if len(rest) > len(RANGE_FIELDS) else STRENGTH_DEFAULT
        return ranges, strength

    def _wire_send(self, send, noise_type, seed, turbulence, colour, range_sliders):
        target, width, height = _captured["background"], _captured["width"], _captured["height"]
        if target is None or width is None or height is None:
            print(f"[{TITLE}] img2img canvas or size sliders not found; 'Put noise into img2img input' disabled.")
            send.interactive = False
            return

        def put_noise(noise_type, seed, turbulence, colour, w, h, *range_values):
            seed = int(seed) if seed is not None and int(seed) >= 0 else random.randrange(2**32)
            with torch.inference_mode():
                img = make_noise(noise_type, w, h, seed, turbulence, colour, range_values, noise_device())
            return noise.to_pil(img)

        send.click(put_noise, inputs=[noise_type, seed, turbulence, colour, width, height, *range_sliders], outputs=[target], show_progress="minimal")

    # ------------------------------------------------------------- txt2img

    @staticmethod
    def _active(p, enabled):
        return bool(enabled) and isinstance(p, StableDiffusionProcessingTxt2Img)

    def process(self, p, enabled, noise_type, denoise, seed, turbulence, colour, *rest):
        if not self._active(p, enabled):
            return
        range_values, strength = self._split(rest)
        noise_type = noise.canonical_type(noise_type)
        params = p.extra_generation_params
        params[KEY] = noise_type
        params[f"{KEY} denoise"] = denoise
        if strength != STRENGTH_DEFAULT:
            params[f"{KEY} strength"] = strength
        params[f"{KEY} seed"] = int(seed)
        if noise_type == "Plasma":
            params[f"{KEY} turbulence"] = turbulence
        if noise_type == "Flat colour":
            params[f"{KEY} colour"] = colour
        else:
            for f, v in zip(RANGE_FIELDS, range_values):
                if int(v) >= 0:
                    params[RANGE_KEYS[f]] = int(v)

    def process_before_every_sampling(self, p, enabled, noise_type, denoise, seed, turbulence, colour, *rest, **kwargs):
        if not self._active(p, enabled) or getattr(p, "is_hr_pass", False):
            return
        range_values, noise_strength = self._split(rest)
        # is_wan only means "Wan-style 5D latent" (also Krea, Qwen-Image,
        # Anima); real video generation is is_wan + dynamic_args.wan, the same
        # check Forge's processing.py uses.
        if getattr(shared.sd_model, "is_wan", False) and getattr(backend_args.dynamic_args, "wan", False):
            print(f"[{TITLE}] not supported for video (Wan) generation; skipped.")
            return

        x = kwargs.get("x")
        if x is None:
            return

        # Noise strength only works for models that add noise on top of the
        # image (SD1.5/SDXL). Flow models (Krea, Flux, Qwen-Image, SD3, ...)
        # expect a fixed noise/image mix per step; less noise just gives them a
        # too-weak input and blurry results. Their predictor type is "const".
        if noise_strength != STRENGTH_DEFAULT:
            predictor = getattr(getattr(p.sd_model.forge_objects.unet, "model", None), "predictor", None)
            if getattr(predictor, "prediction_type", None) == "const":
                print(f"[{TITLE}] noise strength {noise_strength} ignored: only works with SD1.5/SDXL-type models, not flow models.")
                noise_strength = STRENGTH_DEFAULT
                p.extra_generation_params.pop(f"{KEY} strength", None)

        n = x.shape[0]
        seeds = list(p.seeds)[:n] if getattr(p, "seeds", None) else []
        if int(seed) >= 0:
            base = int(seed) + p.iteration * p.batch_size
            seeds = [base + i for i in range(n)]
        elif len(seeds) < n:
            seeds += [random.randrange(2**32) for _ in range(n - len(seeds))]

        device = noise_device()
        imgs = [make_noise(noise_type, p.width, p.height, s, turbulence, colour, range_values, device) for s in seeds]

        if not shared.opts.data.get("plasma_noise_no_gallery", False):
            p.extra_result_images.extend(noise.to_pil(t) for t in imgs)

        batch = torch.stack(imgs).to(shared.device, dtype=torch.float32)
        model = p.sd_model
        had_ini = hasattr(model, "ini_latent")
        ini_before = getattr(model, "ini_latent", None)
        latent = images_tensor_to_samples(batch, approximation_indexes.get(shared.opts.sd_vae_encode_method), model)
        if had_ini:
            model.ini_latent = ini_before  # edit models stash the encoded image as a reference; don't leak ours
        del batch, imgs
        devices.torch_gc()

        if latent.ndim == 4 and x.ndim == 5:
            latent = latent.unsqueeze(2)
        if latent.shape != x.shape:
            print(f"[{TITLE}] latent shape {tuple(latent.shape)} does not match noise {tuple(x.shape)}; skipped.")
            return

        sampler = p.sampler
        strength = float(denoise)

        # One-shot replacement of this sampler's txt2img sample() by img2img
        # sampling from the noise latent. p.denoising_strength is the hires
        # fix value in txt2img, so swap it only for this call. The sampler
        # noise is scaled by noise_strength (1 = unchanged).
        def sample_from_noise(p_, x_, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
            del sampler.sample
            saved = p_.denoising_strength
            p_.denoising_strength = strength
            try:
                sampler_noise = x_ if noise_strength == 1.0 else x_ * noise_strength
                return sampler.sample_img2img(p_, latent.to(x_), sampler_noise, conditioning, unconditional_conditioning, steps=steps, image_conditioning=image_conditioning)
            finally:
                p_.denoising_strength = saved

        sampler.sample = sample_from_noise
