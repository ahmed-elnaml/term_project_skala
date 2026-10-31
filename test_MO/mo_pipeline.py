"""Molden -> selected CUBE files -> ball-and-stick MO renders -> collision-free MO plate.
Run: python mo_pipeline.py --molden CH4_SKALA-1.1.molden
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.patches import ConnectionPatch
from PIL import Image
import pyvista as pv
from pyscf.tools import molden, cubegen

BOHR_TO_ANG = 0.529177210903
COLORS = {'H':'#F4F4F4','C':'#444444','N':'#3155E7','O':'#DB3030','S':'#E6BD25','F':'#50BA50','Cl':'#36B636'}
RADII = {'H':0.30,'C':0.43,'N':0.41,'O':0.40,'S':0.49,'F':0.38,'Cl':0.48}
COVALENT = {'H':0.31,'C':0.76,'N':0.71,'O':0.66,'S':1.05,'F':0.57,'Cl':1.02}


def parse_cube(path):
    """Read axis-aligned PySCF CUBE in Angstrom; reject skewed grids explicitly."""
    with open(path, 'r', encoding='utf-8', errors='replace') as fh:
        fh.readline(); fh.readline()
        head = fh.readline().split()
        nat = abs(int(head[0])); origin = np.array([float(x) for x in head[1:4]])
        counts=[]; axes=[]
        for _ in range(3):
            row=fh.readline().split(); counts.append(int(row[0])); axes.append([float(x) for x in row[1:4]])
        for _ in range(nat): fh.readline()
        if int(head[0]) < 0: raise ValueError('Orbital-index CUBE variant unsupported; use PySCF-generated CUBEs.')
        values=np.fromstring(fh.read(), sep=' ')
    if any(n <= 0 for n in counts):
        raise ValueError('This pipeline expects conventional Bohr-coordinate PySCF CUBEs.')
    if values.size != math.prod(counts):
        raise ValueError(f'CUBE data count mismatch: {values.size} vs {math.prod(counts)}')
    axes=np.asarray(axes)
    if np.max(np.abs(axes-np.diag(np.diag(axes)))) > 1e-7:
        raise ValueError('Skewed CUBE grids are not supported by this renderer.')
    origin *= BOHR_TO_ANG
    spacing=np.diag(axes)*BOHR_TO_ANG
    grid=pv.ImageData(dimensions=counts, spacing=spacing, origin=origin)
    grid.point_data['psi']=values.reshape(counts, order='C').ravel(order='F')
    return grid


def group_rows(rows, tolerance):
    groups=[]
    for row in sorted(rows, key=lambda r:r['energy_ev']):
        if not groups or abs(row['energy_ev']-groups[-1][0]['energy_ev']) > tolerance:
            groups.append([row])
        else: groups[-1].append(row)
    return groups


def select_orbitals(energy, occ, spins, args):
    # For unrestricted input, retain spin-resolved channels; do not merge alpha/beta.
    rows=[]
    for i,(e,o,s) in enumerate(zip(energy,occ,spins)):
        rows.append(dict(index=i, number=i+1, energy_ev=float(e)*27.211386245988,
                         occupation=float(o), spin=str(s)))
    selected=[]
    for spin in sorted(set(r['spin'] for r in rows)):
        channel=sorted((r for r in rows if r['spin']==spin), key=lambda r:r['energy_ev'])
        occupied=[r for r in channel if r['occupation']>1e-5]
        virtual=[r for r in channel if r['occupation']<=1e-5]
        if not occupied: continue
        occupied=occupied[-args.occupied:]
        virtual=virtual[:args.virtual]
        if args.exclude_core_below is not None:
            occupied=[r for r in occupied if r['energy_ev']>=args.exclude_core_below]
        selected += occupied+virtual
    if not selected: raise ValueError('No orbitals selected. Adjust --occupied/--exclude-core-below.')
    return sorted(selected,key=lambda r:(r['spin'],r['energy_ev']))


def add_molecule(plotter, symbols, coords, radius_scale):
    for i in range(len(symbols)):
        for j in range(i+1,len(symbols)):
            distance=np.linalg.norm(coords[i]-coords[j]); cutoff=1.23*(COVALENT.get(symbols[i],0.75)+COVALENT.get(symbols[j],0.75))
            if 0.25 < distance < cutoff:
                mesh=pv.Cylinder(center=(coords[i]+coords[j])/2,direction=coords[j]-coords[i],
                                 radius=0.085*radius_scale,height=distance,resolution=40)
                plotter.add_mesh(mesh,color='#969696',smooth_shading=True)
    for sym,pos in zip(symbols,coords):
        sphere=pv.Sphere(radius=RADII.get(sym,0.4)*radius_scale,center=pos,
                         theta_resolution=64,phi_resolution=64)
        plotter.add_mesh(sphere,color=COLORS.get(sym,'#888888'),smooth_shading=True,
                         ambient=0.35,diffuse=0.6,specular=0.15)


def render_cube(cube, output, symbols, coords, args, view_scale):
    grid=parse_cube(cube)
    values=np.asarray(grid.point_data['psi']); maximum=float(np.max(np.abs(values)))
    iso=args.isovalue
    if maximum <= iso:
        print(f'WARNING: {cube.name}: max |psi|={maximum:.4g} < isovalue={iso:.4g}; lowering isovalue for this orbital')
        iso=maximum*0.5
    plotter=pv.Plotter(off_screen=True,window_size=(args.render_size,args.render_size))
    plotter.set_background('white')
    for sign,color in ((1,'#D93A35'),(-1,'#3169D5')):
        mesh=grid.contour([sign*iso],scalars='psi')
        if mesh.n_points:
            plotter.add_mesh(mesh,color=color,opacity=args.opacity,smooth_shading=True,
                             ambient=0.25,diffuse=0.65,specular=0.18,specular_power=22)
    add_molecule(plotter,symbols,coords,args.atom_scale)
    center=np.mean(coords,axis=0)
    # Camera based on the same molecule-scale for all orbitals, not each CUBE bounding box.
    direction=np.array([1.4,1.1,1.25]); direction/=np.linalg.norm(direction)
    plotter.camera_position=[center+direction*view_scale*3,center,(0,0,1)]
    plotter.camera.parallel_projection=True
    plotter.camera.parallel_scale=view_scale
    plotter.enable_anti_aliasing('ssaa')
    plotter.screenshot(str(output),transparent_background=True)
    plotter.close()


def compose(rows, output, args):
    """One visual row per energy group, independent of physical y energy coordinate.
    This avoids overlaps and prints actual energies as labels (axis is intentionally categorical).
    """
    channels=sorted(set(r['spin'] for r in rows))
    grouped=[]
    for channel in channels:
        sub=[r for r in rows if r['spin']==channel]
        grouped.extend((channel,g) for g in group_rows(sub,args.degeneracy_tolerance))
    grouped.sort(key=lambda pair:np.mean([r['energy_ev'] for r in pair[1]]),reverse=True)
    n=len(grouped)
    fig_height=max(6.0,2.05*n+1.3)
    fig,ax=plt.subplots(figsize=(14,fig_height))
    fig.patch.set_facecolor('white'); ax.set_facecolor('white')
    ax.set_xlim(0,14); ax.set_ylim(-0.9,n-0.1)
    ax.axis('off')
    ax.text(0.2,n-0.2,'Energy (eV)',weight='bold',fontsize=13)
    ax.text(2.6,n-0.2,'Orbital levels / occupations',weight='bold',fontsize=13)
    ax.text(7.4,n-0.2,'Molecular orbital isosurfaces',weight='bold',fontsize=13)
    occ_rows=[r for r in rows if r['occupation']>1e-5]
    virt_rows=[r for r in rows if r['occupation']<=1e-5]
    homo=max((r['energy_ev'] for r in occ_rows),default=None)
    lumo=min((r['energy_ev'] for r in virt_rows),default=None)
    for idx,(channel,group) in enumerate(grouped):
        y=n-1-idx; energy=float(np.mean([r['energy_ev'] for r in group]))
        ax.axhline(y-0.48,color='#E7EAF0',lw=0.8,zorder=0)
        is_homo=homo is not None and abs(energy-homo)<args.degeneracy_tolerance
        is_lumo=lumo is not None and abs(energy-lumo)<args.degeneracy_tolerance
        role='HOMO' if is_homo else ('LUMO' if is_lumo else '')
        ax.text(0.25,y,f'{energy:+.2f}',va='center',fontsize=12,weight='bold')
        if len(channels)>1: ax.text(1.35,y,str(channel),va='center',fontsize=9)
        xs=np.linspace(3.0,5.5,len(group))
        for x,row in zip(xs,group):
            color='#C43A36' if is_homo else ('#3159A6' if is_lumo else '#242D39')
            ax.plot([x-0.31,x+0.31],[y,y],lw=2.7,color=color,solid_capstyle='butt')
            occupation=row['occupation']
            if occupation>=0.5: ax.text(x-0.09,y+0.06,'↑',ha='center',va='bottom',fontsize=15,color='#2457B2')
            if occupation>=1.5: ax.text(x+0.09,y+0.06,'↓',ha='center',va='bottom',fontsize=15,color='#C13D35')
            ax.text(x,y-0.18,f"{row['number']}",ha='center',va='top',fontsize=9)
        if role: ax.text(6.05,y,role,va='center',weight='bold',fontsize=11,color='#C43A36' if is_homo else '#3159A6')
        if len(group)>4: print(f'WARNING: group of {len(group)} images may be crowded.')
        image_xs=np.linspace(8.0,12.65,len(group))
        for x,row in zip(image_xs,group):
            img = (
                Path(__file__).resolve().parent
                / "results"
                / "orbital_images"
                / f"MO_{int(row['number']):03d}.png"
                )
            if not img.exists():
                ax.text(x,y,f"MO {row['number']}\nimage missing",ha='center',va='center',fontsize=9,color='red')
                continue
            with Image.open(img) as im:
                im.thumbnail((270,270)); arr=np.asarray(im.convert('RGBA'))
            box=OffsetImage(arr,zoom=0.43)
            ab=AnnotationBbox(box,(x,y+0.05),frameon=False,box_alignment=(0.5,0.5),pad=0)
            ax.add_artist(ab)
            ax.text(x,y-0.34,f"MO {row['number']}",ha='center',va='top',fontsize=9)
    if homo is not None and lumo is not None:
        ax.text(0.25,-0.62,f'Kohn–Sham HOMO–LUMO gap: {lumo-homo:.2f} eV',fontsize=12,weight='bold')
    fig.suptitle(args.title or 'Molecular orbital energy diagram',fontsize=17,weight='bold',y=0.995)
    fig.text(0.5,0.012,'Rows are spaced for legibility; printed energies are calculated values. Red/blue = opposite orbital phases.',ha='center',fontsize=9,color='#555555')
    fig.subplots_adjust(left=0.035,right=0.99,top=0.965,bottom=0.04)
    fig.savefig(output/'MO_composite.png',dpi=220,facecolor='white')
    fig.savefig(output/'MO_composite.pdf',facecolor='white')
    fig.savefig(output/'MO_composite.svg',facecolor='white')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--molden',required=True,type=Path)
    p.add_argument('--output',default='results',type=Path)
    p.add_argument('--occupied',type=int,default=5,help='Number of occupied orbitals per spin channel')
    p.add_argument('--virtual',type=int,default=4,help='Number of virtual orbitals per spin channel')
    p.add_argument('--exclude-core-below',type=float,default=-40,help='Energy cutoff (eV); set very negative to include core')
    p.add_argument('--isovalue',type=float,default=0.06)
    p.add_argument('--opacity',type=float,default=0.42)
    p.add_argument('--atom-scale',type=float,default=1.25)
    p.add_argument('--grid',type=int,default=90)
    p.add_argument('--render-size',type=int,default=900)
    p.add_argument('--degeneracy-tolerance',type=float,default=0.02)
    p.add_argument('--title',default=None)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    cubes=args.output/'cubes'; cubes.mkdir(exist_ok=True)
    images=args.output/'orbital_images'; images.mkdir(exist_ok=True)
    mol,energy,coeff,occ,irreps,spins=molden.load(str(args.molden))
    energy=np.asarray(energy); occ=np.asarray(occ); spins=np.asarray(spins)
    coeff=np.asarray(coeff)
    if coeff.ndim != 2 or coeff.shape[1] != len(energy):
        raise ValueError('Unexpected Molden orbital coefficient dimensions; inspect spin handling and parser compatibility.')
    rows=select_orbitals(energy,occ,spins,args)
    coords=np.asarray(mol.atom_coords(unit='Angstrom'))
    symbols=[mol.atom_symbol(i) for i in range(mol.natm)]
    span=np.ptp(coords,axis=0)
    view_scale=max(2.0,0.5*np.linalg.norm(span)+1.5)
    with open(args.output/'selected_orbitals.csv','w',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh,fieldnames=['number','index','energy_ev','occupation','spin']); writer.writeheader();writer.writerows(rows)
    for row in rows:
        num=row['number']; cube=cubes/f'MO_{num:03d}.cube'; image=images/f'MO_{num:03d}.png'
        print(f'Generating MO {num} ({row["energy_ev"]:+.2f} eV)')
        cubegen.orbital(mol,str(cube),coeff[:,row['index']],nx=args.grid,ny=args.grid,nz=args.grid,margin=4.0)
        render_cube(cube,image,symbols,coords,args,view_scale)
    compose(rows,args.output,args)
    print(f'Completed: {args.output.resolve()}')

if __name__=='__main__': main()
