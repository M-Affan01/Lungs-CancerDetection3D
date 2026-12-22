"""3D CT analysis: load a chest CT volume, find the lungs, airways, vessels and
nodule candidates, measure them, and build 3D surface models.

    volume_io   read NIfTI files and DICOM folders into Hounsfield units
    analysis    segmentation and measurements (lung volume, emphysema, nodules)
    meshes      triangle surfaces for the 3D view (marching cubes)
"""
