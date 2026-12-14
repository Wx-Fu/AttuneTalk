"""Language-aware alignment initialization without loading a model for 'auto'."""


def ensure_alignment(models, language, device, model_dir, loader):
    if not language or language == "auto":
        raise ValueError("A detected language is required for word alignment")
    if (
        models.get("align") is None
        or (models.get("align_meta") or {}).get("language") != language
    ):
        model, metadata = loader(
            language_code=language, device=device, model_dir=model_dir
        )
        models.update(align=model, align_meta=metadata)
    return models["align"], models["align_meta"]
