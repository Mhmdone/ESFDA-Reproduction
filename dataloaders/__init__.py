__all__ = ["MyDataset", "PatientDataset", "MyBatchSampler"]


def __getattr__(name):
    # Keep the optional Albumentations pipeline out of the RIGA+ path.
    if name in __all__:
        from . import dataloaders
        return getattr(dataloaders, name)
    raise AttributeError(name)
