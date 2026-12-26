import shutil
import subprocess

from setuptools import Command, setup


R_INSTALL_HUGE = (
    "if (!requireNamespace('huge', quietly = TRUE)) "
    "install.packages('huge', repos='https://cloud.r-project.org', quiet=TRUE); "
    "library(huge); "
    "cat('huge', as.character(packageVersion('huge')), 'ready\\n')"
)


class InstallR(Command):
    description = "install the R package huge with Rscript"
    user_options = []

    def initialize_options(self):
        pass

    def finalize_options(self):
        pass

    def run(self):
        rscript = shutil.which("Rscript")
        if rscript is None:
            raise RuntimeError("Rscript not found on PATH. Install R and add its bin folder to PATH.")
        subprocess.run([rscript, "-e", R_INSTALL_HUGE], check=True)


setup(
    name="weighted_multiscale_graphical_lasso",
    version="0.1.0",
    packages=[
        "solvers",
        "path_algorithm",
        "fusion_weights",
        "convergence_analysis",
        "simulation",
        "edge_recovery",
        "cluster_recovery",
        "application",
    ],
    install_requires=[
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "networkx",
        "rpy2>=3.5,<3.6",
        "adjustText",
        "yfinance",
        "requests",
        "numba",
        "joblib",
        "jupyter",
        "ipykernel",
        "pylearn-parsimony @ https://github.com/neurospin/pylearn-parsimony/archive/0b1dc22af428a4c759d7c424a13f60dad2465e45.zip",
    ],
    cmdclass={"install_r": InstallR},
)
