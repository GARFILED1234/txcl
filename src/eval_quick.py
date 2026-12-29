import cv2, numpy as np, os
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def calculate_psnr(img1, img2):
    return psnr(img1, img2, data_range=255)

def calculate_ssim(img1, img2):
    return ssim(img1, img2, channel_axis=2, data_range=255)

def calculate_niqe(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    kernel = np.ones((7,7))/49
    mu = cv2.filter2D(gray, -1, kernel)
    sigma = np.sqrt(np.abs(cv2.filter2D(gray*gray, -1, kernel) - mu*mu))
    mscn = (gray - mu) / (sigma + 1)
    return float(np.std(mscn))

def calculate_brisque(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    kx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]])
    ky = np.array([[-1,-2,-1],[0,0,0],[1,2,1]])
    gx = cv2.filter2D(gray, -1, kx)
    gy = cv2.filter2D(gray, -1, ky)
    mag = np.sqrt(gx**2 + gy**2)
    return float(np.mean(mag) / (np.std(mag) + 1))

test_high = 'data/LOL/test/high'
results_root = 'results/images'

methods = {
    'histogram_eq': '直方图均衡化',
    'gamma': 'Gamma矫正',
    'clahe': 'CLAHE',
    'zerodce': 'Zero-DCE',
    'improved_zerodce': '改进Zero-DCE',
}

print('=' * 72)
print('{:20s} {:>10s} {:>10s} {:>10s} {:>10s}'.format('方法', 'PSNR', 'SSIM', 'NIQE', 'BRISQUE'))
print('-' * 72)

for dir_name, display_name in methods.items():
    enhanced_dir = os.path.join(results_root, dir_name)
    if not os.path.exists(enhanced_dir): continue
    psnr_l, ssim_l, niqe_l, brisque_l = [], [], [], []
    for fname in os.listdir(enhanced_dir):
        enh = cv2.imread(os.path.join(enhanced_dir, fname))
        gt_path = os.path.join(test_high, fname)
        if enh is None: continue
        if os.path.exists(gt_path):
            gt = cv2.imread(gt_path)
            psnr_l.append(calculate_psnr(enh, gt))
            ssim_l.append(calculate_ssim(enh, gt))
        niqe_l.append(calculate_niqe(enh))
        brisque_l.append(calculate_brisque(enh))
    
    a_psnr = np.mean(psnr_l) if psnr_l else 0
    a_ssim = np.mean(ssim_l) if ssim_l else 0
    a_niqe = np.mean(niqe_l) if niqe_l else 0
    a_brisque = np.mean(brisque_l) if brisque_l else 0
    
    print('{:20s} {:10.2f} {:10.4f} {:10.4f} {:10.4f}'.format(display_name, a_psnr, a_ssim, a_niqe, a_brisque))

print('=' * 72)
