from setuptools import setup, find_packages

setup(
    name="image-classifier",
    version="1.0.0",
    description="CIFAR-10 Image Classifier using SVM and scikit-learn",
    author="Your Name",
    python_requires=">=3.8",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "scikit-learn>=1.3",
        "matplotlib>=3.7",
        "numpy>=1.24",
        "joblib>=1.3",
    ],
    extras_require={
        "dev": ["pytest>=7.0"],
    },
)
