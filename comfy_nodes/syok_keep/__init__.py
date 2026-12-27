"""Syok's own two nodes for the 3D model job (ComfyUI V1 node API, no other packages).

SyokKeepMesh passes the decoded shape and colours through and writes them to <output>/keep/pre_reduction.pt BEFORE the triangles
are reduced, so that reduction and baking (nodes 26 to 35) can be redone later without making the shape again.
SyokLoadMesh reads that file back. See workflows/mesh/README.md."""
import json
import os

import torch

import folder_paths
from comfy_api.latest import Types

KEEP_FILE = os.path.join("keep", "pre_reduction.pt")


class SyokKeepMesh:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mesh": ("MESH",), "voxel_colors": ("VOXEL",)}}

    RETURN_TYPES = ("MESH", "VOXEL")
    FUNCTION = "keep"
    CATEGORY = "syok"

    def keep(self, mesh, voxel_colors):
        path = os.path.join(folder_paths.get_output_directory(), KEEP_FILE)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {"vertices": mesh.vertices.cpu(), "faces": mesh.faces.cpu(),
                "coords": voxel_colors.data.cpu(), "colors": voxel_colors.voxel_colors.cpu().half(),
                "resolution": int(voxel_colors.resolution)}
        torch.save(data, path + ".tmp")
        os.replace(path + ".tmp", path)
        with open(os.path.join(os.path.dirname(path), "pre_reduction.json"), "w") as f:
            json.dump({"triangles": int(mesh.faces.shape[-2])}, f)
        return (mesh, voxel_colors)


class SyokLoadMesh:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"file": ("STRING", {"default": "pre_reduction.pt"})}}

    RETURN_TYPES = ("MESH", "VOXEL")
    FUNCTION = "load"
    CATEGORY = "syok"

    def load(self, file):
        # only a file name: it is read from this job's input folder
        path = os.path.join(folder_paths.get_input_directory(), os.path.basename(file))
        d = torch.load(path, map_location="cpu", weights_only=True)
        return (Types.MESH(vertices=d["vertices"], faces=d["faces"]),
                Types.VOXEL(d["coords"], d["colors"].float(), d["resolution"]))


NODE_CLASS_MAPPINGS = {"SyokKeepMesh": SyokKeepMesh, "SyokLoadMesh": SyokLoadMesh}
