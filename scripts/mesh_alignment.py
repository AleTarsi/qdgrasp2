import open3d as o3d
import numpy as np
import copy
import os 
from ruamel.yaml import YAML
import trimesh

from qdgrasp2.utils import ruamel_list_format 

from qdgrasp2.paths import OBJ_MODELS_DIR



def draw_registration_result(source, target, transformation):
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    
    print("Source points: ", np.asarray(source_temp.points).shape)
    print("Target points: ", np.asarray(target_temp.points).shape)
    
    source_temp.paint_uniform_color([1, 0.706, 0])
    target_temp.paint_uniform_color([0, 0.651, 0.929])
    source_temp.transform(transformation)
    o3d.visualization.draw_geometries([source_temp, target_temp],
                                      zoom=0.4559,
                                      front=[0.6452, -0.3036, -0.7011],
                                      lookat=[1.9892, 2.0208, 1.8945],
                                      up=[-0.2779, -0.9482, 0.1556])
    
def preprocess_point_cloud(pcd, voxel_size):
    print(":: Downsample with a voxel size %.3f." % voxel_size)
    pcd_down = pcd.voxel_down_sample(voxel_size)

    radius_normal = voxel_size * 2
    print(":: Estimate normal with search radius %.3f." % radius_normal)
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))

    radius_feature = voxel_size * 5
    print(":: Compute FPFH feature with search radius %.3f." % radius_feature)
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100))
    return pcd_down, pcd_fpfh

def execute_global_registration(source_down, target_down, source_fpfh,
                                target_fpfh, voxel_size, distance_threshold):
    
    print(":: RANSAC registration on downsampled point clouds.")
    print("   Since the downsampling voxel size is %.3f," % voxel_size)
    print("   we use a liberal distance threshold %.3f." % distance_threshold)
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_down, target_down, source_fpfh, target_fpfh, True,
        distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        3, [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(
                0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                distance_threshold)
        ], o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999))
    return result

def refine_registration(source, target, source_fpfh, target_fpfh, voxel_size, result_ransac, icp_distance_threshold):
    
    print(":: Point-to-plane ICP registration is applied on original point")
    print("   clouds to refine the alignment. This time we use a strict")
    print("   distance threshold %.3f." % icp_distance_threshold)
    result = o3d.pipelines.registration.registration_icp(
        source, target, icp_distance_threshold, result_ransac.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=2000, relative_fitness=1e-6, relative_rmse=1e-6))
    return result

def run_ransac_icp(source_mesh, target_mesh, voxel_size, ransac_distance_threshold, icp_distance_threshold, verbose=True):
    
    print(":: Load two point clouds and disturb initial pose.")

    # read meshes and convert to point clouds
    mesh1 = o3d.io.read_triangle_mesh(source_mesh)
    mesh2 = o3d.io.read_triangle_mesh(target_mesh)
    source = mesh1.sample_points_uniformly(number_of_points=10000)
    target = mesh2.sample_points_uniformly(number_of_points=10000)

    # if verbose:
    #     draw_registration_result(source, target, np.identity(4))

    source_down, source_fpfh = preprocess_point_cloud(source, voxel_size)
    target_down, target_fpfh = preprocess_point_cloud(target, voxel_size)
    
    result_ransac = execute_global_registration(source_down, target_down,
                                                source_fpfh, target_fpfh,
                                                voxel_size, ransac_distance_threshold)


    result_icp = refine_registration(source, target, source_fpfh, target_fpfh,
                                    voxel_size, result_ransac, icp_distance_threshold)

    print(result_icp)
        
    return source, target, result_icp


def main(label: str, method_source: str, method_target: str):
    
    verbose = True
    
    path_source = os.path.join(OBJ_MODELS_DIR, f"reconstructed_{label}_{method_source}", f"reconstructed_{label}_{method_source}.obj")
    path_target = os.path.join(OBJ_MODELS_DIR, f"reconstructed_{label}_{method_target}", f"reconstructed_{label}_{method_target}.obj")
    
    mesh = trimesh.load(path_source)
    
    size = mesh.bounding_box.extents
    max_size = max(size)
    voxel_size = max_size / 50
    
    
    ransac_distance_threshold = voxel_size * 2.5
    icp_distance_threshold = voxel_size * 0.5
    
    count = 500
    while count > 0:
        source, target, result_icp = run_ransac_icp(path_source, path_target, voxel_size, ransac_distance_threshold, icp_distance_threshold, verbose=True)
        correspondences = len(result_icp.correspondence_set)
        if correspondences > 1800:
            break
        else:
            print("Not enough correspondences found, retrying...")
            count -= 1
            
            if count == 0:
                print("Failed to find enough correspondences after 500 attempts.")
                exit(1)
    
    print(result_icp)
    
    print(result_icp.transformation)
        
    if verbose:
        draw_registration_result(source, target, result_icp.transformation)
    
    yaml = YAML()
    yaml.default_flow_style = None
    
    with open(os.path.join(OBJ_MODELS_DIR, f"reconstructed_{label}_{method_source}", f"transformation_{method_source}_to_{method_target}.yaml"), 'w') as f:
        yaml.dump(ruamel_list_format(result_icp.transformation), f)
        
    return result_icp.transformation
    

if __name__ == "__main__":
    
    method_source= "nksr"
    method_target= "sam3d"
    label = "earmuffs"
    
    main(label, method_source, method_target)