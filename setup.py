from setuptools import setup
import os
from glob import glob

package_name = "skidpad_icp"

setup(
    name=package_name,
    version="1.0.0",
    py_modules=[
        "skidpad_node",
        "skidpad_pipeline",
        "skidpad_icp",
        "skidpad_slicer",
        "skidpad_template",
    ],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        # Install launch files
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        # Install CSV data files
        (os.path.join("share", package_name, "data"), glob("*.csv")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ASU Racing Team",
    maintainer_email="team@example.com",
    description="Skidpad ICP prior-map registration and path tracking for FS-AI",
    license="MIT",
    entry_points={
        "console_scripts": [
            "skidpad_node = skidpad_node:main",
        ],
    },
)
