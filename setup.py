from setuptools import setup, find_packages

setup(
    name="fraud-detection",
    version="0.1.0",
    description="Insurance claim fraud detection pipeline",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "pandas>=1.3.0",
        "numpy>=1.21.0",
        "scikit-learn>=1.0.0",
        "lightgbm>=4.0.0",
        "joblib>=1.1.0",
        "optuna>=3.0.0",
        "mlflow>=2.0.0",
        "zenml>=0.40.0",
        "evidently>=0.4.0",
    ],
)
