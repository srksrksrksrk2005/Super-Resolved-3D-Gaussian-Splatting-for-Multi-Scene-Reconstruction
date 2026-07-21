import struct
import numpy as np
import open3d as o3d


def read_points3d_bin(path):
    with open(path, "rb") as f:
        num_points = struct.unpack("<Q", f.read(8))[0]

        xyz = []
        rgb = []

        for _ in range(num_points):
            data = f.read(43)
            if len(data) < 43:
                break

            unpacked = struct.unpack("<QdddBBBd", data)

            x, y, z = unpacked[1:4]
            r, g, b = unpacked[4:7]

            track_len = struct.unpack("<Q", f.read(8))[0]

            # safety check
            if track_len > 10000:
                continue

            f.read(track_len * 8)

            xyz.append([x, y, z])
            rgb.append([r, g, b])

    return np.array(xyz), np.array(rgb) / 255.0


# 🔹 CHANGE THIS PATH
bin_path = r"data_all_sr/buddha/sparse/0/points3D.bin"

# Load data
xyz, rgb = read_points3d_bin(bin_path)

# Create point cloud
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(xyz)
pcd.colors = o3d.utility.Vector3dVector(rgb)

print("Original points:", len(pcd.points))


# =========================
# 🔥 CLEANING (IMPORTANT)
# =========================

# Downsample (makes it denser visually)
pcd = pcd.voxel_down_sample(voxel_size=0.01)

# Remove noise
pcd, _ = pcd.remove_statistical_outlier(
    nb_neighbors=20,
    std_ratio=1.5
)

print("After cleaning:", len(pcd.points))


# =========================
# 🔥 CENTER + SCALE
# =========================

pcd.translate(-pcd.get_center())

scale = 1 / np.max(np.linalg.norm(np.asarray(pcd.points), axis=1))
pcd.scale(scale, center=(0, 0, 0))


# =========================
# 🔥 SAVE CLEAN VERSION (optional)
# =========================

o3d.io.write_point_cloud("clean_pointcloud.ply", pcd)


# =========================
# 🔥 VISUALIZATION
# =========================

o3d.visualization.draw_geometries(
    [pcd],
    zoom=0.8,
    front=[0, 0, -1],
    lookat=[0, 0, 0],
    up=[0, -1, 0]
)
