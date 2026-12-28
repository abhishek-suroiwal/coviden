"""COVIDEn: fifteen pretrained CNNs on chest X-rays, combined by voting and stacking."""

__version__ = "3.0.0"

# The class index used by every model, matrix and image list in this project.
CLASSES = ("normal", "pneumonia", "COVID-19")
COVID = CLASSES.index("COVID-19")
