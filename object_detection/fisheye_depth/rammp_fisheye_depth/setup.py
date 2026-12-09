from setuptools import setup

package_name = "rammp_fisheye_depth"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Sarvesh Prajapati",
    maintainer_email="prajapati.s@northeastern.edu",
    description="Metric depth and parking-zone clearance around the robot from its fisheyes",
    license="Proprietary",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "fisheye_mounts = rammp_fisheye_depth.mounts_node:main",
            "fisheye_surround_offline = rammp_fisheye_depth.offline:main",
            "fisheye_depth_node = rammp_fisheye_depth.node:main",
            "build_engine = rammp_fisheye_depth.engine:main",
        ]
    },
)
