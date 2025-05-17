""" Setup script for imp_cfm package. """

from setuptools import setup, find_packages

long_description = ('TODO')

setup(
    name="imp_cfm",
    author="Vaidotas Simkus",
    description=("CFMI: Flow Matching for Missing Data Imputation"),
    long_description=long_description,
    long_description_content_type='text/markdown',
    url="https://github.com/vsimkus/cfmi",
    packages=find_packages()
)
