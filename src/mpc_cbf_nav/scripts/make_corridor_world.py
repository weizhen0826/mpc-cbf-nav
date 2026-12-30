#!/usr/bin/env python3
"""由 params.yaml 的 corridor_irregular 產生 worlds/corridor_irregular.world。
碰撞體 = 真實形狀（矩形 / 圓柱）；紙箱等為外觀。修改 objects 後重新執行即可。"""
import math
import os

import yaml

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(PKG, "config", "params.yaml")) as f:
    SC = yaml.safe_load(f)["scenarios"]["corridor_irregular"]
n=[0]
def mat(m):
    if m.startswith('Gazebo/'): return '<material><script><uri>file://media/materials/scripts/gazebo.material</uri><name>%s</name></script></material>'%m
    return '<material><ambient>%s 1</ambient><diffuse>%s 1</diffuse><specular>0.1 0.1 0.1 1</specular></material>'%(m,m)
def vis(geom,pose,m=None):
    n[0]+=1
    return '        <visual name="v%d"><pose>%s</pose><geometry>%s</geometry>%s</visual>\n'%(n[0],pose,geom,mat(m) if m else '')
box=lambda x,y,z:'<box><size>%g %g %g</size></box>'%(x,y,z)
cyl=lambda r,l:'<cylinder><radius>%g</radius><length>%g</length></cylinder>'%(r,l)
sph=lambda r:'<sphere><radius>%g</radius></sphere>'%r
mesh=lambda u,s=1:'<mesh><uri>model://%s</uri><scale>%s</scale></mesh>'%(u,s if isinstance(s,str) else '%g %g %g'%(s,s,s))
def carton(x,y,z,yaw,lx,ly,h=.3):   # 紙箱模型原尺寸 0.5 x 0.4 x 0.3，z = 底面高度
    return vis(mesh('cardboard_box/meshes/cardboard_box.dae','%g %g %g'%(1.25931896*lx/.5,1.007455168*ly/.4,.755591376*h/.3)),'%g %g %g 0 0 %g'%(x,y,z,yaw))
def model(name,pose,body,comment=''):
    return ('    <!-- %s -->\n'%comment if comment else '')+'    <model name="%s">\n      <static>true</static>\n      <pose>%s</pose>\n      <link name="link">\n%s      </link>\n    </model>\n'%(name,pose,body)
LOOK = {
 'plant': vis(cyl(.17,.32),'0 0 .16 0 0 0','0.75 0.72 0.68')+vis(cyl(.15,.02),'0 0 .325 0 0 0','0.2 0.13 0.08')+vis(cyl(.02,.6),'0 0 .6 0 0 0','0.35 0.22 0.12')
   +''.join(vis(sph(r),'%g %g %g 0 0 0'%p,'%g %g %g'%c) for r,p,c in [(.19,(0,0,1.02),(.13,.38,.12)),(.15,(.12,.05,.85),(.16,.45,.14)),(.15,(-.11,.07,.88),(.12,.34,.11)),(.14,(.02,-.13,.83),(.18,.48,.16)),(.12,(.03,.03,1.2),(.17,.46,.15))]),
 'cabinet': vis(box(.45,.45,1.05),'0 0 .525 0 0 0','0.55 0.6 0.65')+''.join(vis(box(.41,.01,.3),'0 -.228 %g 0 0 0'%z,'0.66 0.71 0.76')+vis(box(.12,.02,.02),'0 -.24 %g 0 0 0'%(z+.08),'0.2 0.2 0.2')+vis(box(.41,.01,.3),'0 .228 %g 0 0 0'%z,'0.66 0.71 0.76')+vis(box(.12,.02,.02),'0 .24 %g 0 0 0'%(z+.08),'0.2 0.2 0.2') for z in (.2,.53,.86)),
 'person': vis(mesh('person_standing/meshes/standing.dae'),'0 0 0.02 0 0 1.5708'),
 'trash': vis(mesh('first_2015_trash_can/meshes/trash_can.dae'),'0 0 0 0 0 0'),
 'cone': vis(mesh('construction_cone/meshes/construction_cone.dae',7.8),'0 0 0 0 0 0'),
 'bench': vis(box(1.2,.35,.05),'0 0 .43 0 0 0','Gazebo/Wood')+''.join(vis(box(.06,.33,.41),'%g 0 .205 0 0 0'%x,'0.2 0.2 0.22') for x in (-.5,.5))+vis(box(1.0,.05,.05),'0 0 .15 0 0 0','0.2 0.2 0.22'),
}
HEIGHT = {'plant':1.2,'cabinet':1.05,'person':1.75,'trash':.75,'cone':.7,'bench':.455,'carton':.3}
def part(i, p):
    """回傳 (位姿, 內容)；疊在上層的紙箱縮小並略微轉向，仍在底層輪廓內。"""
    look=p['look']; h=HEIGHT[look]*(1+p.get('stack',0)*.9)
    if 'circle' in p:
        x,y,r=p['circle']; yaw=0; g=cyl(r,h)
    else:
        x,y,yaw,lx,ly=p['box']; g=box(lx,ly,h)
    body='        <collision name="collision"><pose>0 0 %g 0 0 0</pose><geometry>%s</geometry></collision>\n'%(h/2,g)
    if look=='carton':
        z,k=0,1.0
        for j in range(p.get('stack',0)+1):
            body+=carton(0,0,z,(0,.12,-.15)[j%3],lx*k,ly*k,.3*k); z+=.3*k; k*=.84
    else: body+=LOOK[look]
    return '%g %g 0 0 0 %g'%(x,y,yaw),body
Y0,Y1,X0,X1=-1.5,2.3,-1.5,11.5; L=X1-X0; cx=(X0+X1)/2; cy=(Y0+Y1)/2
def solid(name,x,y,z,sx,sy,sz,m):
    return '        <collision name="%s"><pose>%g %g %g 0 0 0</pose><geometry>%s</geometry></collision>\n'%(name,x,y,z,box(sx,sy,sz))+vis(box(sx,sy,sz),'%g %g %g 0 0 0'%(x,y,z),m)
WALL='0.88 0.86 0.80'; TRIM='0.35 0.33 0.30'
def door(x):
    y=Y1
    return (vis(box(1.06,.05,2.13),'%g %g 1.065 0 0 0'%(x,y-.015),'0.30 0.22 0.16')+vis(box(.92,.05,2.05),'%g %g 1.025 0 0 0'%(x,y-.03),'Gazebo/Wood')
     +vis(box(.18,.02,.6),'%g %g 1.5 0 0 0'%(x+.22,y-.056),'0.6 0.75 0.82')+vis(sph(.035),'%g %g 1.0 0 0 0'%(x-.36,y-.08),'0.75 0.75 0.75')
     +vis(box(.28,.015,.12),'%g %g 1.75 0 0 0'%(x-.75,y-.01),'0.15 0.3 0.5'))
corr=(vis(box(L,Y1-Y0,.002),'%g %g 0.001 0 0 0'%(cx,cy),'0.80 0.79 0.75')
 +''.join(vis(box(.012,Y1-Y0,.002),'%g %g .0015 0 0 0'%(X0+.65*i,cy),'0.55 0.54 0.51') for i in range(1,20))
 +''.join(vis(box(L,.012,.002),'%g %g .0015 0 0 0'%(cx,Y0+.6333*i),'0.55 0.54 0.51') for i in range(1,6))
 +solid('far',cx,Y1+.05,1.25,L,.1,2.5,WALL)+solid('near',cx,Y0-.05,.2,L,.1,.4,WALL)+solid('end',X1+.05,cy,1.25,.1,Y1-Y0+.2,2.5,WALL)
 +vis(box(L,.02,.1),'%g %g .05 0 0 0'%(cx,Y1-.01),TRIM)+vis(box(L,.02,.1),'%g %g .05 0 0 0'%(cx,Y0+.01),TRIM)+vis(box(.02,Y1-Y0,.1),'%g %g .05 0 0 0'%(X1-.01,cy),TRIM)
 +vis(box(L,.12,.03),'%g %g .415 0 0 0'%(cx,Y0-.05),TRIM)
 +door(.6)+door(4.6)+door(9.9)
 +vis(box(1.5,.03,.9),'7.2 %g 1.5 0 0 0'%(Y1-.015),'0.30 0.22 0.16')+vis(box(1.4,.03,.8),'7.2 %g 1.5 0 0 0'%(Y1-.025),'0.62 0.45 0.28')
 +''.join(vis(box(.21,.01,.297),'%g %g %g 0 %g 0'%(6.7+.3*i,Y1-.045,1.5+(.12 if i%2 else -.08),.05*(i-1)),c) for i,c in enumerate(['0.95 0.95 0.95','0.95 0.85 0.4','0.95 0.95 0.95','0.55 0.75 0.9']))
 +vis(cyl(.07,.42),'2.2 %g .75 0 0 0'%(Y1-.09),'0.8 0.05 0.05')+vis(cyl(.025,.08),'2.2 %g 1.0 0 0 0'%(Y1-.09),'0.1 0.1 0.1')+vis(box(.2,.01,.2),'2.2 %g 1.35 0 0 0'%(Y1-.006),'0.8 0.05 0.05')
 +vis(box(.5,.04,.18),'%g %g 2.25 0 0 1.5708'%(X1-.02,cy),'0.05 0.6 0.25'))
out='''<?xml version="1.0" ?>
<!-- 由 scripts/make_corridor_world.py 產生，請勿手動修改。不規則障礙物，碰撞體為真實形狀。
     牆面有碰撞，但 MPC 不考慮牆；面向鏡頭的牆只做 0.4 m 高，以免擋住視線。 -->
<sdf version="1.6">
  <world name="corridor_irregular">
    <include><uri>model://ground_plane</uri></include>
    <light name="main" type="directional">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.62 0.61 0.58 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
      <attenuation><range>1000</range><constant>0.9</constant><linear>0.01</linear><quadratic>0.001</quadratic></attenuation>
      <direction>-0.25 0.35 -0.9</direction>
    </light>
    <scene>
      <ambient>0.45 0.45 0.47 1</ambient>
      <background>0.75 0.78 0.82 1</background>
      <shadows>false</shadows>
    </scene>

    <physics type="ode">
      <real_time_update_rate>1000.0</real_time_update_rate>
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1</real_time_factor>
    </physics>
    <gui>
      <camera name="user_camera"><pose>CAMPOSE</pose></camera>
    </gui>

'''.replace('CAMPOSE','4.9 -8 7.5 0 0.74 1.5708')
out+=model('corridor','0 0 0 0 0 0',corr,'走廊：地板、牆、門、公佈欄、滅火器、出口標示')
n_part=0
for o in SC['objects']:
    for p in o['parts']:
        n_part+=1; pose,body=part(n_part,p); out+=model('obs_%d'%n_part,pose,body,o['name'])
out+=model('goal_marker','%g %g 0.005 0 0 0'%tuple(SC['goal'][:2]),vis(cyl(.12,.01),'0 0 0 0 0 0','0.1 0.8 0.2'),'終點標記（無碰撞）')
end='  </world>\n</sdf>\n'
path=os.path.join(PKG,'worlds','corridor_irregular.world')
open(path,'w').write(out+end)
print('已產生',path)
