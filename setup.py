import re
from pathlib import Path

from setuptools import setup

VERSION = "1.4.1"
REPO_URL = "https://github.com/jmcarpenter2/swifter"


def long_description():
    """
    README.md for the PyPI project page. Its repo-relative links and images would break on PyPI,
    so point them at this version's tag on GitHub (the release pushes the tag before uploading).
    """
    readme = (Path(__file__).parent / "README.md").read_text(encoding="utf-8")
    readme = re.sub(
        r"\]\(/?assets/", f"](https://raw.githubusercontent.com/jmcarpenter2/swifter/{VERSION}/assets/", readme
    )
    return re.sub(r"\]\((docs|examples)/", rf"]({REPO_URL}/blob/{VERSION}/\1/", readme)


setup(
    name="swifter",
    packages=["swifter"],  # this must be the same as the name above
    version=VERSION,
    description="A package which efficiently applies any function to a pandas dataframe or series in the fastest available manner",
    long_description=long_description(),
    long_description_content_type="text/markdown",
    author="Jason Carpenter",
    author_email="jcarpenter@manifold.ai",
    url=REPO_URL,  # use the URL to the github repo
    download_url=f"{REPO_URL}/archive/{VERSION}.tar.gz",
    keywords=["pandas", "dask", "apply", "function", "parallelize", "vectorize"],
    install_requires=[
        "pandas>=1.0.0",
        "psutil>=5.6.6",
        "dask[dataframe]>=2.10.0",
        "tqdm>=4.33.0",
    ],
    extras_require={
        "groupby": ["ray>=1.0.0"],
        "notebook": ["ipywidgets>=7.0.0"],
    },
    classifiers=[],
)
