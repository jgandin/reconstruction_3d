import cv2
import numpy as np
import glob
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import open3d as o3d

# === Paramètres ===
taille_carre_mm = 5.0
motif_taille = (47, 31)
chemin_images = r"C:\Users\julie\OneDrive\Documents\ipsi_3a\Imagerie_3D\calib\calib*.jpg"
dossier_sauvegarde = r"C:\Users\julie\OneDrive\Documents\ipsi_3a\Imagerie_3D\calib\res"
os.makedirs(dossier_sauvegarde, exist_ok=True)

# === Préparation des points objets (3D) ===
objets_3D = np.zeros((motif_taille[0]*motif_taille[1], 3), np.float32)
objets_3D[:, :2] = np.mgrid[0:motif_taille[0], 0:motif_taille[1]].T.reshape(-1, 2) * taille_carre_mm

liste_points_objet, liste_points_image = [], []
images = glob.glob(chemin_images)

if not images:
    print("Aucune image trouvée pour la calibration.")
    exit()

# === Détection des coins ===
pourcentage = 30
for chemin_image in images:
    image = cv2.imread(chemin_image)
    if image is None:
        print(f"Erreur de lecture : {chemin_image}")
        continue

    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gris = cv2.equalizeHist(gris)
    gris = cv2.GaussianBlur(gris, (5, 5), 0)

    reussi, coins = cv2.findChessboardCorners(gris, motif_taille)
    if not reussi:
        reussi, coins = cv2.findChessboardCornersSB(gris, motif_taille, None)

    if reussi:
        coins_optimises = cv2.cornerSubPix(
            gris, coins, (11, 11), (-1, -1),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )
        liste_points_objet.append(objets_3D)
        liste_points_image.append(coins_optimises)
        cv2.drawChessboardCorners(image, motif_taille, coins_optimises, reussi)
        sortie_image = os.path.join(dossier_sauvegarde, "det_" + os.path.basename(chemin_image))
        cv2.imwrite(sortie_image, image)
        print("Détection réussie :", os.path.basename(chemin_image))
    else:
        print("Échec de la détection :", os.path.basename(chemin_image))

# === Calibration ===
if not liste_points_objet:
    print("Aucune mire détectée, calibration impossible.")
    exit()

reussite, matrice_intrinseque, distorsion, rotations, translations = cv2.calibrateCamera(
    liste_points_objet, liste_points_image, gris.shape[::-1], None, None
)

# === Sauvegarde des résultats ===
chemin_npz = os.path.join(dossier_sauvegarde, "parametres_camera.npz")
np.savez(chemin_npz, mtx=matrice_intrinseque, dist=distorsion, rvecs=rotations, tvecs=translations)
print("Paramètres sauvegardés dans :", chemin_npz)



# Fichier de calibration
param_file = r"C:\Users\julie\OneDrive\Documents\ipsi_3a\Imagerie_3D\calib\res\cam_params.npz"

# Seuil Lowe pour les appariements
ratio_seuil = 0.6

# Répertoire de sortie des correspondances visualisées
output_dir = "C:\\Users\\julie\\OneDrive\\Documents\\ipsi_3a\\Imagerie_3D\\resultat"


# Chargement de la calibration
données = np.load(param_file)
K       = données['mtx'].astype(np.float64)
dist    = données['dist'].astype(np.float64)

# Création des dossiers de sortie
os.makedirs(output_dir, exist_ok=True)

# Initialisation du détecteur SIFT et du matcher BF
sift = cv2.SIFT_create()
bf   = cv2.BFMatcher()


images_dir = r"C:\Users\julie\OneDrive\Documents\conversion"
image_files = sorted(glob.glob(os.path.join(images_dir, "viff.*.jpg")))


if len(image_files) < 2:
    raise Exception("Il faut au moins deux images pour lancer la reconstruction.")

# --- STRUCTURES DE DONNÉES POUR LA RECONSTRUCTION INCRÉMENTALE ---
map_pts3D        = []        # chaque élément est un vecteur (x, y, z)
map_descriptors  = []        # chaque élément est un vecteur descriptor de dimension 128
kp_to_3didx_list = []        # Pour chaque image traitée, on gardera un mapping keypoint_idx → indice dans map_pts3D
liste_position_chaque_image = []                   # Liste des poses (R, t) de chaque image dans le repère global

# === ÉTAPE 1 : TRAITER LA PREMIÈRE PAIRE (img0 ↔ img1) POUR INITIALISER LE NUAGE 3D ===
path1, path2 = image_files[0], image_files[1]
name1, name2 = os.path.basename(path1), os.path.basename(path2)

img1_color = cv2.imread(path1)
img2_color = cv2.imread(path2)
if img1_color is None or img2_color is None:
    raise Exception(f"Impossible de charger {name1} ou {name2}")

img1_gray = cv2.cvtColor(img1_color, cv2.COLOR_BGR2GRAY)
img2_gray = cv2.cvtColor(img2_color, cv2.COLOR_BGR2GRAY)
img1 = cv2.undistort(img1_gray, K, dist)
img2 = cv2.undistort(img2_gray, K, dist)

kp1, des1 = sift.detectAndCompute(img1, None)
kp2, des2 = sift.detectAndCompute(img2, None)
if des1 is None or des2 is None:
    raise Exception("Pas assez de descripteurs sur les deux premières images.")

raw_matches = bf.knnMatch(des1, des2, k=2)
good_matches = [m for m, n in raw_matches if m.distance < ratio_seuil * n.distance]
print(f"[Initial] Correspondances retenues ({name1} ↔ {name2}) : {len(good_matches)}")
if len(good_matches) < 8:
    raise Exception("Pas assez de correspondances initiales pour estimer la géométrie essentielle.")




pts1 = np.array([kp1[m.queryIdx].pt for m in good_matches], dtype=np.float32)
pts2 = np.array([kp2[m.trainIdx].pt for m in good_matches], dtype=np.float32)

E, maskE = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
if E is None or maskE is None:
    raise Exception("findEssentialMat a échoué sur la première paire.")

inliers1 = pts1[maskE.ravel() == 1]
inliers2 = pts2[maskE.ravel() == 1]
if inliers1.shape[0] < 8:
    raise Exception("Pas assez d'inliers après findEssentialMat.")

R1, R2, t_vec = cv2.decomposeEssentialMat(E)

def count_in_front(Rc, tc, P1, in1, in2):
    M2 = np.hstack((Rc, tc.reshape(3, 1)))
    P2 = K @ M2
    homog = cv2.triangulatePoints(P1, P2, in1.T, in2.T)
    homog /= homog[3]
    pts3d = homog[:3].T
    depth1 = pts3d[:, 2]
    Z2 = (Rc[2].dot(pts3d.T) + tc[2]).reshape(-1)
    return np.count_nonzero((depth1 > 0) & (Z2 > 0))

R_total = np.eye(3)
t_total = np.zeros((3, 1))
P1_init = K @ np.hstack((R_total, t_total))

candidats = [(R1,  t_vec), (R1, -t_vec), (R2,  t_vec), (R2, -t_vec)]
best_R, best_t, best_count = None, None, -1
for Rc, tc in candidats:
    tc_norm = tc / np.linalg.norm(tc)
    count = count_in_front(Rc, tc_norm, P1_init, inliers1, inliers2)
    if count > best_count:
        best_R    = Rc.copy()
        best_t    = (tc_norm).reshape(3, 1).copy()
        best_count = count

if best_count < 8:
    raise Exception("Aucune solution (R, t) valide pour la première paire.")

R_total = best_R.copy()
t_total = best_t.copy()
liste_position_chaque_image.append((np.eye(3), np.zeros((3, 1))))
liste_position_chaque_image.append((R_total.copy(), t_total.copy()))

P2_init = K @ np.hstack((R_total, t_total))

homog_init = cv2.triangulatePoints(P1_init, P2_init, inliers1.T, inliers2.T)
homog_init /= homog_init[3]
pts3d_init = homog_init[:3].T

kp1_to_3didx = {}
kp2_to_3didx = {}

idx_3d = 0
for i, m in enumerate(good_matches):
    if maskE.ravel()[i] == 1:
        qidx = m.queryIdx
        tidx = m.trainIdx
        map_pts3D.append(pts3d_init[idx_3d].tolist())
        map_descriptors.append(des1[qidx].tolist())
        kp1_to_3didx[qidx] = idx_3d
        kp2_to_3didx[tidx] = idx_3d
        idx_3d += 1

kp_to_3didx_list.append(kp1_to_3didx)
kp_to_3didx_list.append(kp2_to_3didx)

print(f"[Initial] Nuage 3D initial : {len(map_pts3D)} points triangulés.")

map_pts3D_arr       = np.array(map_pts3D,       dtype=np.float32)
map_descriptors_arr = np.array(map_descriptors, dtype=np.float32)

# === ÉTAPE 2 : TRAITER LES IMAGES SUIVANTES (de idx=2 à fin) PAR INCRÉMENTAL SOLVEPNP ===
for idx_img in range(2, len(image_files)):
    pathN = image_files[idx_img]
    nameN = os.path.basename(pathN)
    print(f"\n[Image {idx_img}] Traitement de {nameN}")

    imgN_color = cv2.imread(pathN)

    imgN_gray = cv2.cvtColor(imgN_color, cv2.COLOR_BGR2GRAY)
    imgN = cv2.undistort(imgN_gray, K, dist)

    kpN, desN = sift.detectAndCompute(imgN, None)


    bf_3d2d = cv2.BFMatcher()
    raw_matches_3d = bf_3d2d.knnMatch(map_descriptors_arr, desN, k=2)
    good_3d2d = [m for m, n in raw_matches_3d if m.distance < ratio_seuil * n.distance]


    points3d_correspondants = []
    points2d_correspondants = []
    kpN_to_3didx = {}
    for m in good_3d2d:
        idx_3d_pt = m.queryIdx
        idx_kpN   = m.trainIdx
        points3d_correspondants.append(map_pts3D_arr[idx_3d_pt])
        points2d_correspondants.append(kpN[idx_kpN].pt)
        if idx_kpN not in kpN_to_3didx:
            kpN_to_3didx[idx_kpN] = idx_3d_pt

    points3d_correspondants = np.array(points3d_correspondants, dtype=np.float32)
    points2d_correspondants = np.array(points2d_correspondants, dtype=np.float32)

    retval, rvec, tvec, inliers_pnp = cv2.solvePnPRansac(
        objectPoints=points3d_correspondants,
        imagePoints=points2d_correspondants,
        cameraMatrix=K,
        distCoeffs=None,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not retval or inliers_pnp is None or len(inliers_pnp) < 6:
        print(f"solvePnP a échoué ou trop peu d'inliers ({0 if inliers_pnp is None else len(inliers_pnp)}) pour {nameN}.")
        kp_to_3didx_list.append(kpN_to_3didx)
        liste_position_chaque_image.append((None, None))
        continue

    Rn, _ = cv2.Rodrigues(rvec)
    tn   = tvec.reshape(3, 1)

    liste_position_chaque_image.append((Rn.copy(), tn.copy()))
    kp_to_3didx_list.append(kpN_to_3didx)
    print(f"[Image {idx_img}] Pose estimée par solvePnP (inliers : {len(inliers_pnp)})")

    R_prev, t_prev = liste_position_chaque_image[idx_img - 1]
    R_curr, t_curr = Rn, tn
    if R_prev is None or t_prev is None:
        print(f"Pose précédente introuvable, pas de triangulation entre img{idx_img-1} et img{idx_img}.")
        continue

    path_prev = image_files[idx_img - 1]
    img_prev_color = cv2.imread(path_prev)
    img_prev_gray  = cv2.cvtColor(img_prev_color, cv2.COLOR_BGR2GRAY)
    img_prev = cv2.undistort(img_prev_gray, K, dist)
    kp_prev, des_prev = sift.detectAndCompute(img_prev, None)
    if des_prev is None or len(kp_prev) < 8:
        print(f"Pas assez de keypoints sur l'image précédente pour trianguler.")
        continue

    raw_matches_2d = bf.knnMatch(des_prev, desN, k=2)
    good_2d2d = [m for m, n in raw_matches_2d if m.distance < ratio_seuil * n.distance]

    pts_prev_to_tri = []
    pts_curr_to_tri = []
    new_descriptors  = []
    new_kp_indices_curr = []
    new_kp_indices_prev = []
    new_3d_indices = []

    kp_prev_to_3didx = kp_to_3didx_list[idx_img - 1]
    kp_curr_to_3didx = kpN_to_3didx
    for m in good_2d2d:
        idx_kp_prev = m.queryIdx
        idx_kp_curr = m.trainIdx
        if idx_kp_prev in kp_prev_to_3didx or idx_kp_curr in kp_curr_to_3didx:
            continue
        pts_prev_to_tri.append(kp_prev[idx_kp_prev].pt)
        pts_curr_to_tri.append(kpN[idx_kp_curr].pt)
        new_descriptors.append(desN[idx_kp_curr])
        new_kp_indices_curr.append(idx_kp_curr)
        new_kp_indices_prev.append(idx_kp_prev)

    if len(pts_prev_to_tri) < 8:
        print(f"Pas assez de correspondances 2D-2D non mappées ({len(pts_prev_to_tri)}) pour trianguler.")
        continue

    pts_prev_to_tri = np.array(pts_prev_to_tri, dtype=np.float32)
    pts_curr_to_tri = np.array(pts_curr_to_tri, dtype=np.float32)

    P_prev = K @ np.hstack((R_prev, t_prev))
    P_curr = K @ np.hstack((R_curr, t_curr))

    homog_new = cv2.triangulatePoints(P_prev, P_curr, pts_prev_to_tri.T, pts_curr_to_tri.T)
    homog_new /= homog_new[3]
    pts3d_new = homog_new[:3].T

    for i in range(len(pts3d_new)):
        pt3d = pts3d_new[i]
        map_pts3D.append(pt3d.tolist())
        map_descriptors.append(new_descriptors[i].tolist())
        new_idx_3d = len(map_pts3D) - 1
        kp_prev_to_3didx[new_kp_indices_prev[i]] = new_idx_3d
        kpN_to_3didx[new_kp_indices_curr[i]]    = new_idx_3d

    kp_to_3didx_list[idx_img] = kpN_to_3didx

    print(f"[Image {idx_img}] Ajouté {len(pts3d_new)} nouveaux points 3D.")

    map_pts3D_arr       = np.array(map_pts3D,       dtype=np.float32)
    map_descriptors_arr = np.array(map_descriptors, dtype=np.float32)


if len(map_pts3D) == 0:
    print("Aucun point 3D n’a été reconstruit, rien à afficher.")
else:
    # Conversion en tableau numpy
    nuage = np.array(map_pts3D, dtype=np.float32)

    # Étape 1 : nettoyage simple (suppression des points extrêmes)


    # nuage : ton tableau numpy (N x 3) contenant les points 3D
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(nuage)
    # Supprimer les outliers (voisins = 20, écart-type max = 2.0)
    pcd_clean, inliers = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    # Extraire le nuage filtré
    nuage_filtré = np.asarray(pcd_clean.points)
    print(f"{len(nuage) - len(nuage_filtré)} outliers supprimés")

    # Sécurité : si le filtrage laisse trop peu de points, on garde tout
    if nuage_filtré.shape[0] < 20:
        nuage_filtré = nuage

    # Étape 2 : centrage et mise à l’échelle du nuage
    barycentre = np.mean(nuage_filtré, axis=0)
    nuage_cent = nuage_filtré - barycentre
    étendue = np.max(np.ptp(nuage_cent, axis=0))
    if étendue > 0:
        nuage_norm = nuage_cent / étendue
    else:
        nuage_norm = nuage_cent

    # Étape 3 : affichage avec Open3D + repères d'axes ajoutés
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(nuage_norm)
    couleur_rouge = np.array([[1.0, 0.0, 0.0]])
    pcd.colors = o3d.utility.Vector3dVector(np.repeat(couleur_rouge, len(nuage_norm), axis=0))

    # === Préparer les repères des caméras + sphères + labels ===

    repères_caméras = []
    sphères_caméras = []

    for idx_cam, (R, t) in enumerate(liste_position_chaque_image):
        if R is None or t is None:
            continue  # On skippe les poses ratées

        # Repère d'axes
        repère_cam = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t.flatten()
        repère_cam.transform(T)
        repères_caméras.append(repère_cam)

        # Sphère à la position caméra (pour mieux voir la position exacte)
        sphère = o3d.geometry.TriangleMesh.create_sphere(radius=0.02)
        sphère.paint_uniform_color([0.0, 0.0, 1.0])  # bleu
        sphère.translate(t.flatten())
        sphères_caméras.append(sphère)

        # Log dans la console
        print(f"Prise {idx_cam} - Position caméra : {t.flatten()}")

    # === Affichage final ===
    print(f"Nuage final : {len(nuage_norm)} points affichés avec {len(repères_caméras)} caméras.")

    # Repère global (grand)
    repère_global = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)

    # Assemblage pour affichage
    elements_a_afficher = [pcd, repère_global] + repères_caméras + sphères_caméras

    o3d.visualization.draw_geometries(
        elements_a_afficher,
        window_name="Visualisation 3D - Nuage + Caméras + Prises",
        zoom=0.7,
        front=[0.0, 0.0, -1.0],
        lookat=[0, 0, 0],
        up=[0, -1, 0]
    )


