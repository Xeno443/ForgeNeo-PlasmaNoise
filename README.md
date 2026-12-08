# ForgeNeo-PlasmaNoise

Start **Forge Neo** txt2img from a noise image instead of an empty latent, for
more colour, contrast and composition variety. A port of the ComfyUI
workflow *noise image → VAE Encode → KSampler (denoise < 1)* from
[comfy-plasma / dazzle-comfy-plasma-fast](https://github.com/DazzleNodes/dazzle-comfy-plasma-fast).

## txt2img

Enable the **Plasma Noise** accordion. The first pass then starts from the
VAE-encoded noise image at the given **Denoising strength** (lower keeps more
of the noise's colours and layout; see below for the range). Hires
fix runs as usual on top of the result.

- **Denoising strength depends on the model.** On models with a *Zero
  Terminal SNR* noise schedule (many v-pred models, e.g. NoobAI v-pred; the
  infotext then shows `Noise Schedule: Zero Terminal SNR`) the noise image is
  drowned at high values: 0.77 and above makes hardly any difference. Seen on
  such a model (SDXL, Euler, 20 steps):
  - ~0.7: subtle; works better with colour-friendly prompt words
    (`colorful`, `vibrant`), which let the model keep the noise's colours
    instead of correcting them towards its usual palette
  - ~0.6: colours and composition clearly follow the noise
  - ~0.5: strong; the plasma shows up as literal colour clouds in the image
- **Noise strength** (default 1 = normal) scales the sampler noise added on
  top of the noise image, like `latent_noise` of ComfyUI's Plasma KSampler.
  Lower values let the noise image steer even at a high denoising strength;
  too low gets smeary. Ancestral / SDE samplers (Euler a, DPM++ SDE, ...) add
  fresh noise every step, so it has less effect with them.
  **SD1.5/SDXL-type models only.** Flow models (Krea, Flux, Qwen-Image,
  Chroma, SD3, Anima, ...) expect a fixed noise/image mix per step; less noise
  only gives blurry, washed-out results there, so the slider is ignored for
  them (console note).
- **Fewer steps:** like img2img, only part of the schedule runs (e.g. 0.6 on
  8 steps runs about 4-5 steps), unless *Settings → img2img: always do the
  exact steps* is enabled.
- **Size** follows the generation size (the first-pass size with hires fix).
- **Batch:** every image gets its own noise. With noise seed -1 it uses that
  image's seed; with a fixed seed it uses seed, seed+1, ...
- **Preview:** the noise images are added to the output gallery after the
  results, like ControlNet's preprocessor output.
- **Infotext:** the settings are written to the PNG info and restored by
  *Read generation parameters* / PNG Info → *Send to txt2img*.

## img2img

**Put noise into img2img input** fills the img2img canvas with a noise image
at the img2img width/height (noise seed -1 = random).

## Noise types

| Type | |
|---|---|
| Plasma | Fractal clouds (midpoint displacement). **Turbulence**: lower = smoother, larger clouds; higher = more static. |
| Random (uniform) | TV static, three independent values per pixel. |
| Random (gaussian) | Static centred on grey. |
| Grey (mono static) | Black-and-white static: one value per pixel, remapped into each channel's range (so the ranges can tint it). |
| Pink (bright static) | Coloured static biased towards bright values (cube root). |
| Brown (very bright static) | The same, biased even more towards bright (ninth root). |
| Flat colour | One solid colour (colour picker). |

Grey / Pink / Brown are named after the ComfyUI nodes ("Grey", "Pink",
"Brown"; those old names still work in pasted infotext and API calls). They
are not colours, and not real pink/brown noise either: they only differ in
brightness distribution.

**Value / channel ranges** (0-255) limit how dark/bright the noise gets (value)
and each channel's range. -1 = unset: channels fall back to the value range,
which falls back to 0-255.

Plasma is a vectorised rewrite. It looks the same as the ComfyUI node but
gives a different image for the same seed.

## Settings

*Settings → Plasma Noise*: device used for generating the noise (GPU/CPU), and
whether to append the noise images to the gallery.

## Compatibility

Disabled, it only adds its UI. Enabled, it acts on the txt2img first pass
only (hires fix, ADetailer and other img2img passes are untouched). Known
interactions:

- **ControlNet inpaint preprocessors** (inpaint_only, inpaint_noobai, ...) in
  txt2img inject their image into the starting noise; with Plasma Noise that
  injection gets weaker and the result is unpredictable. Don't combine them.
- **Spectrum** places its "stop caching" point on the full step count; with
  fewer steps actually run, the last steps may stay cached (slightly lower
  quality). Same as Spectrum with normal img2img.
- **Video (Wan) generation** is not supported and is skipped with a console
  message.

## Install

*Extensions → Install from URL* with
`https://github.com/Xeno443/ForgeNeo-PlasmaNoise`, or clone / copy the
folder into `extensions/`, then restart the UI.

## License

MIT, see [LICENSE](LICENSE).
