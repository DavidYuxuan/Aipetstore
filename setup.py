"""
Setup script for Aipetstore package.
"""

from setuptools import setup, find_packages
import os

# Read the contents of README file
with open('README.md', encoding='utf-8') as f:
    long_description = f.read()

# Read requirements
with open('requirements.txt', encoding='utf-8') as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith('#')]

setup(
    name='aipetstore',
    version='1.0.0',
    author='Aipetstore Team',
    author_email='your.email@example.com',
    description='Pet Breed Classification Framework using Qwen3-VL',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/Aipetstore',
    packages=find_packages(),
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Scientific/Engineering :: Image Recognition',
    ],
    python_requires='>=3.8',
    install_requires=requirements,
    entry_points={
        'console_scripts': [
            'aipetstore-train=train:main',
            'aipetstore-inference=inference:main',
            'aipetstore-demo=demo:main',
        ],
    },
)

