import cv2, numpy as np, subprocess
W,H=864,480
def load(p):
    raw=subprocess.run(["ffmpeg","-v","error","-i",p,"-f","rawvideo","-pix_fmt","bgr24","-"],capture_output=True,check=True).stdout
    return np.frombuffer(raw,np.uint8).reshape(-1,H,W,3)
det=cv2.FaceDetectorYN.create("/tmp/h3w/models/face_detection_yunet_2023mar.onnx","",(W,H),0.6)
rec=cv2.FaceRecognizerSF.create("/tmp/h3w/models/face_recognition_sface_2021dec.onnx","")
def best(img):
    det.setInputSize((img.shape[1],img.shape[0])); _,f=det.detect(img); return f[np.argmax(f[:,2]*f[:,3])]
ph=cv2.imread("/tmp/h3w/syok-swap/fixtures/h3/fictional_man.jpg"); pf=rec.feature(rec.alignCrop(ph,best(ph)))
S={}
for m in ["ref2va","b25","b20"]:
    v=load(f"/tmp/h3w/ab/swap_{m}/h3.mp4"); S[m]=np.array([rec.match(pf,rec.feature(rec.alignCrop(x,best(x))),cv2.FaceRecognizerSF_FR_COSINE) for x in v])
    d=np.abs(np.diff(v.astype(np.int16),axis=0)).mean(); print(m,"mean frame-to-frame change %.2f"%d)
for a,b in [("ref2va","b25"),("ref2va","b20"),("b20","b25")]:
    d=S[a]-S[b]; rng=np.random.default_rng(0)
    bs=[rng.choice(d,len(d)).mean() for _ in range(2000)]
    print(f"{a}-{b}: mean {d.mean():+.3f}  {a} higher in {100*(d>0).mean():.0f}% of frames  95% CI [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] (frames are correlated, CI optimistic)")
