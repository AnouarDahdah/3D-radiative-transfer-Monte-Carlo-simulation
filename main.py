import argparse, time
import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from geometry import GEOMETRIES
from mpl_toolkits.mplot3d import Axes3D

def sample_cosine_hemisphere(n_rays, normals, rng):
    u1 = rng.random(n_rays); u2 = rng.random(n_rays)
    r = np.sqrt(u1); phi = 2.0*np.pi*u2
    x_loc = r*np.cos(phi); y_loc = r*np.sin(phi); z_loc = np.sqrt(np.maximum(0.0,1.0-u1))
    up = np.where(np.abs(normals[:,2:3])<0.9, np.array([[0.0,0.0,1.0]]), np.array([[1.0,0.0,0.0]]))
    tangent = np.cross(up, normals); tangent /= np.linalg.norm(tangent,axis=1,keepdims=True)+1e-12
    bitangent = np.cross(normals, tangent)
    dirs = x_loc[:,None]*tangent + y_loc[:,None]*bitangent + z_loc[:,None]*normals
    dirs /= np.linalg.norm(dirs,axis=1,keepdims=True)+1e-12
    return dirs

def run_radiative_monte_carlo_3d(mesh, source_face_mask, T_source=1000.0, kappa=0.25, emissivity=0.85, n_rays=40000, max_bounces=12, seed=42):
    sigma=5.670374419e-8; rng=np.random.default_rng(seed)
    source_indices=np.flatnonzero(source_face_mask)
    face_areas=mesh.area_faces; source_areas=face_areas[source_indices]
    total_source_area=float(np.sum(source_areas)); source_probs=source_areas/total_source_area
    total_power_W=emissivity*sigma*total_source_area*(T_source**4); ray_power_W=total_power_W/n_rays
    chosen_faces=rng.choice(source_indices,size=n_rays,p=source_probs)
    v0=mesh.vertices[mesh.faces[chosen_faces,0]]; v1=mesh.vertices[mesh.faces[chosen_faces,1]]; v2=mesh.vertices[mesh.faces[chosen_faces,2]]
    r1=rng.random(n_rays); r2=rng.random(n_rays); sqrt_r1=np.sqrt(r1)
    origins=(1-sqrt_r1)[:,None]*v0+(sqrt_r1*(1-r2))[:,None]*v1+(sqrt_r1*r2)[:,None]*v2
    emit_normals=mesh.face_normals[chosen_faces].copy()
    directions=sample_cosine_hemisphere(n_rays,emit_normals,rng)
    eps_offset=1e-5; origins=origins+eps_offset*directions
    active=np.ones(n_rays,dtype=bool); face_absorbed_W=np.zeros(len(mesh.faces)); gas_absorbed_W=0.0; escaped_W=0.0
    intersector=trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    for _ in range(max_bounces):
        if not np.any(active): break
        active_idx=np.flatnonzero(active); act_origins=origins[active_idx]; act_dirs=directions[active_idx]
        locations,ray_indices,tri_indices=intersector.intersects_location(ray_origins=act_origins,ray_directions=act_dirs,multiple_hits=False)
        has_hit=np.zeros(len(active_idx),dtype=bool); hit_dist=np.full(len(active_idx),np.inf); hit_pos=np.zeros((len(active_idx),3)); hit_tri=np.full(len(active_idx),-1,dtype=np.int64)
        if len(ray_indices)>0:
            dists=np.linalg.norm(locations-act_origins[ray_indices],axis=1)
            has_hit[ray_indices]=True; hit_dist[ray_indices]=dists; hit_pos[ray_indices]=locations; hit_tri[ray_indices]=tri_indices
        if kappa>0.0:
            u_abs=np.clip(rng.random(len(active_idx)),1e-12,1.0); s_abs=-np.log(u_abs)/kappa
        else:
            s_abs=np.full(len(active_idx),np.inf)
        absorbed_in_gas=s_abs<hit_dist; still_flying=(~absorbed_in_gas)&has_hit; escaped=(~absorbed_in_gas)&(~has_hit)
        n_gas=int(np.sum(absorbed_in_gas))
        if n_gas>0: gas_absorbed_W+=n_gas*ray_power_W; active[active_idx[absorbed_in_gas]]=False
        n_esc=int(np.sum(escaped))
        if n_esc>0: escaped_W+=n_esc*ray_power_W; active[active_idx[escaped]]=False
        if np.any(still_flying):
            sf_local=np.flatnonzero(still_flying); sf_global=active_idx[sf_local]; tri_hit=hit_tri[sf_local]
            surf_normals=mesh.face_normals[tri_hit].copy(); incoming_dirs=act_dirs[sf_local]
            flip=np.sum(surf_normals*incoming_dirs,axis=1)>0.0; surf_normals[flip]*=-1.0
            u_refl=rng.random(len(sf_local)); reflected=u_refl>emissivity; absorbed_on_wall=~reflected
            if np.any(absorbed_on_wall):
                abs_tris=tri_hit[absorbed_on_wall]; np.add.at(face_absorbed_W,abs_tris,ray_power_W); active[sf_global[absorbed_on_wall]]=False
            if np.any(reflected):
                refl_local=sf_local[reflected]; refl_global=active_idx[refl_local]
                new_dirs=sample_cosine_hemisphere(len(refl_local),surf_normals[reflected],rng)
                new_origins=hit_pos[refl_local]+eps_offset*new_dirs
                origins[refl_global]=new_origins; directions[refl_global]=new_dirs
    remaining_W=float(np.sum(active))*ray_power_W
    face_flux_W_m2=face_absorbed_W/np.maximum(face_areas,1e-12)
    return {"total_source_power_W":total_power_W,"gas_absorbed_W":gas_absorbed_W,"wall_absorbed_total_W":float(np.sum(face_absorbed_W)),"escaped_W":escaped_W,"remaining_unterminated_W":remaining_W,"face_absorbed_W":face_absorbed_W,"face_flux_W_m2":face_flux_W_m2}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--geometry",default="box_baffle",choices=list(GEOMETRIES.keys())); parser.add_argument("--all",action="store_true"); args=parser.parse_args()
    geoms=list(GEOMETRIES.keys()) if args.all else [args.geometry]
    for geom in geoms:
        mesh=GEOMETRIES[geom]()
        face_centers=mesh.triangles_center
        source_mask = face_centers[:,0] <= np.percentile(face_centers[:,0],5)
        res=run_radiative_monte_carlo_3d(mesh,source_mask)
        print(f"{geom}: emitted={res['total_source_power_W']:.1f} gas={res['gas_absorbed_W']:.1f} wall={res['wall_absorbed_total_W']:.1f} maxflux={res['face_flux_W_m2'].max():.1f}")
        flux=res["face_flux_W_m2"]
        fig=plt.figure(figsize=(7,5)); ax=fig.add_subplot(111,projection="3d")
        sc=ax.scatter(face_centers[:,0],face_centers[:,1],face_centers[:,2],c=flux,cmap="inferno",s=6)
        plt.colorbar(sc,ax=ax,label="Flux [W/m^2]"); ax.set_title(geom)
        fig.savefig(f"{geom}.png",dpi=150); plt.close(fig)

if __name__=="__main__":
    main()
