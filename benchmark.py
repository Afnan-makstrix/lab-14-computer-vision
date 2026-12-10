"""Small deterministic sliding-window experiment. Coordinates are xyxy."""
import cv2 as c, numpy as np, matplotlib.pyplot as p
from sklearn.svm import SVC
from sklearn.metrics import precision_recall_curve,average_precision_score
from matplotlib.patches import Rectangle
rng=np.random.default_rng(81)
hog=c.HOGDescriptor((32,32),(16,16),(8,8),(8,8),9)
def feat(a):
    a=c.resize(a,(32,32))
    bits=sum((np.roll(a,(i,j),(0,1))>=a).astype(int)<<k for k,(i,j) in enumerate([(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1)]))
    return np.r_[hog.compute(a).flatten(),np.bincount(bits.ravel(),minlength=256)/1024]
def scene():
    a=rng.normal(108,12,(96,128)).astype('float32')
    boxes=[]
    for x,r in [(38,int(rng.choice([10,18]))),(67,18)]:
        y=int(rng.integers(30,67))
        c.circle(a,(x,y),r,65,-1)
        c.circle(a,(x,y),r-4,int(rng.integers(130,213)),-1)
        boxes.append((x-r,y-r,x+r,y+r))
    c.ellipse(a,(103,45),(12,5),-40,0,360,250,-1)
    c.circle(a,(95,60),3,235,-1)
    a+=12*np.sin(np.indices(a.shape)[1]/16)
    return c.GaussianBlur(a,(5,5),1).astype('uint8'),boxes
def crop(a,b):
    x,y,u,v=b
    return feat(a[y:v,x:u])
def iou(a,b):
    x,y,u,v=a
    s,t,w,h=b
    i=max(0,min(u,w)-max(x,s))*max(0,min(v,h)-max(y,t))
    return i/((u-x)*(v-y)+(w-s)*(h-t)-i)
def nms(rows,t=.4):
    keep=[]
    for score,b in sorted(rows,reverse=True):
        if all(iou(b,k)<=t for _,k in keep): keep.append((score,b))
    return keep
X,Y=[],[]
for _ in range(50):
    a,g=scene()
    for b in g+[(86,28,118,60),(0,0,20,20),(12,25,32,45),(52,60,84,92)]:
        X.append(crop(a,b))
        Y.append(int(max(iou(b,k) for k in g)>=.5))
model=SVC(kernel='linear').fit(X,Y)
scores=[];hits=[]
for n in range(24):
    a,g=scene()
    boxes=[(x,y,x+d,y+d) for d in (20,36) for x in range(0,129-d,6) for y in range(0,97-d,6)]
    rows=nms(zip(model.decision_function([crop(a,b) for b in boxes]),boxes))
    if n==3: example=a,g.copy(),rows
    for score,b in rows:
        k=max(g,key=lambda k:iou(b,k),default=None)
        hit=k is not None and iou(b,k)>=.5
        if hit:g.remove(k)
        scores.append(score);hits.append(hit)
P,R,T=precision_recall_curve(hits,scores)
R*=sum(hits)/48
ap=average_precision_score(hits,scores)*sum(hits)/48
print(round(ap,3))
p.rcParams.update({'text.color':'white','axes.labelcolor':'white','xtick.color':'white','ytick.color':'white','svg.fonttype':'none'})
f,ax=p.subplots(2,2,figsize=(12,8),facecolor='#211632',layout='constrained')
a,g,rows=example
for z in ax.flat:
    z.set_facecolor('#352449')
    z.spines[:].set_visible(False)
for z,bs,color,title in [(ax[0,0],g,'#b6ef73','01   Reference boxes'),(ax[0,1],[b for s,b in rows if s>=0],'#ff89bb','02   SVM detections at margin 0')]:
    z.imshow(a,cmap='inferno')
    z.axis('off')
    z.set_title(title,loc='left',color=color)
    for x,y,u,v in bs:z.add_patch(Rectangle((x,y),u-x,v-y,fill=False,ec=color,lw=2))
z,w=ax[1]
z.fill_between(R,P,step='pre',alpha=.2,color='#b6ef73'); z.step(R,P,color='#b6ef73',where='pre',lw=2)
z.set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1.05),title=f'03   Synthetic AP at IoU 0.50 = {ap:.3f}')
w.plot(T,P[:-1],color='#ff89bb',label='Precision')
w.plot(T,R[:-1],color='#b6ef73',label='Recall')
w.legend(facecolor='#352449')
w.set(xlabel='SVM decision margin',title='04   Choosing a cutoff')
f.suptitle('VISION   14     |     Finding overlapping targets',fontsize=18)
f.savefig('benchmark.svg')
