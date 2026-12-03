import sys
import os
import uproot
import ROOT
import awkward as ak
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

file_sm = sys.argv[1]
file_smeft_pos = sys.argv[2]
file_smeft_neg = sys.argv[3]
output_file = sys.argv[4]        # Tabulated output file (e.g. results.txt)
output_dir = sys.argv[5]         # Folder where likelihood plots are saved

# Create the plot folder if it does not already exist
os.makedirs(output_dir, exist_ok=True
            
def open_root(file, label_file):
    with uproot.open(file) as f:
        events = f["Events"]
        print(events.keys())
        w = events["Weight_weight"].array()
        pdg_ids = events["LHEPart_pdgId"].array()

        if label_file in ["LHEPart_eta", "LHEPart_phi", "LHEPart_theta"]:
            # Take the difference of the values for the two final-state vector bosons
            x = events[label_file].array()
            x_w_plus = x[pdg_ids == 24][:, -1]
            x_w_minus = x[pdg_ids == -24][:, -1]
            datas = np.abs(x_w_plus - x_w_minus)

        elif label_file == "missing_energy":
            # Missing energy = sum of the final-state neutrino energies (pdgId: 12, 14, 16, -12, -14, -16)
            px = events["LHEPart_px"].array()
            py = events["LHEPart_py"].array()
            pz = events["LHEPart_pz"].array()
            is_neutrino = (abs(pdg_ids) == 12) | (abs(pdg_ids) == 14) | (abs(pdg_ids) == 16)
            energy_neutrinos = np.sqrt(px**2 + py**2 + pz**2)
            datas = ak.sum(energy_neutrinos[is_neutrino], axis=1)

        elif label_file.endswith("_plus"):
            # Variable specific to the W+ (pdgId == 24)
            base_var = label_file.replace("_plus", "")
            x = events[base_var].array()
            datas = x[pdg_ids == 24][:, -1]

        elif label_file.endswith("_minus"):
            # Variable specific to the W- (pdgId == -24)
            base_var = label_file.replace("_minus", "")
            x = events[base_var].array()
            datas = x[pdg_ids == -24][:, -1]

        else:
            x = events[label_file].array()
            datas = x[(pdg_ids == 24) | (pdg_ids == -24)][:, -1]

        return datas, w

def title(label_name):
    titles = {
        "eta": "#Delta#eta W bosons; #Delta#eta; Events",
        "theta": "#Delta#theta W bosons; #Delta#theta; Events",
        "phi": "#Delta#varphi W bosons; #Delta#varphi; Events",
        "pt_plus": "p_{T} W^{+} boson; p_{T} [GeV]; Events",
        "pt_minus": "p_{T} W^{-} boson; p_{T} [GeV]; Events",
        "px": "p_{x} W bosons; p_{x} [GeV]; Events",
        "py": "p_{y} W bosons; p_{y} [GeV]; Events",
        "pz_plus": "p_{z} W^{+} boson; p_{z} [GeV]; Events",
        "pz_minus": "p_{z} W^{-} boson; p_{z} [GeV]; Events",
        "missing_energy": "Missing Energy (E_{miss}); E_{miss} [GeV]; Events",
        "pz_incoming": "p_{z} e incoming; p_{z} [GeV]; Events"
    }
    return titles.get(label_name, f"{label_name}; {label_name}; Events")

def find_bin(x_sm, x_smeft):
    all_data = np.concatenate([np.array(x_sm), np.array(x_smeft)])
    return float(np.max(all_data)), float(np.min(all_data))

def get_histogram(x_sm, w_sm, x_smeft_pos, w_smeft_pos, x_smeft_neg, w_smeft_neg, title_str, save_name):
    M, m = find_bin(x_sm, x_smeft_pos)
    bins = 30

    h_sm = ROOT.TH1F("h_sm_" + save_name, title_str, bins, m, M)
    h_smeft_pos = ROOT.TH1F("h_smeft_pos_" + save_name, "SMEFT Pos", bins, m, M)
    h_smeft_neg = ROOT.TH1F("h_smeft_neg_" + save_name, "SMEFT Neg", bins, m, M)

    h_sm.SetDirectory(0)
    h_smeft_pos.SetDirectory(0)
    h_smeft_neg.SetDirectory(0)

    h_sm.Sumw2()
    h_smeft_pos.Sumw2()
    h_smeft_neg.Sumw2()

    for i, w_i in zip(x_sm, w_sm):
        h_sm.Fill(i, w_i)
    for u, w_u in zip(x_smeft_pos, w_smeft_pos):
        h_smeft_pos.Fill(u, w_u)
    for v, w_v in zip(x_smeft_neg, w_smeft_neg):
        h_smeft_neg.Fill(v, w_v)

    n_bins = h_sm.GetNbinsX()
    sm_counts = [h_sm.GetBinContent(i) for i in range(1, n_bins + 1)]
    smeft_pos_counts = [h_smeft_pos.GetBinContent(i) for i in range(1, n_bins + 1)]
    smeft_neg_counts = [h_smeft_neg.GetBinContent(i) for i in range(1, n_bins + 1)]

    bin_edges = [h_sm.GetXaxis().GetBinLowEdge(i) for i in range(1, n_bins + 2)]

    return sm_counts, smeft_pos_counts, smeft_neg_counts, bin_edges

def solve_sistem(dat_sm, dat_smeft_pos, dat_smeft_neg):
    c = 10
    N_0 = np.array(dat_sm)
    N_1 = np.array(dat_smeft_pos)
    N_neg1 = np.array(dat_smeft_neg)
    Quad = 0.5 * (N_1 + N_neg1 - 2 * N_0) / (c**2)
    Lin = 0.5 * (N_1 - N_neg1) / c
    return Lin, Quad

def label(plot_label):
    mapping = {
        "eta": ("eta.png", "LHEPart_eta"),
        "phi": ("phi.png", "LHEPart_phi"),
        "px": ("px.png", "LHEPart_px"),
        "py": ("py.png", "LHEPart_py"),
        "pz_plus": ("pz_plus.png", "LHEPart_pz_plus"),
        "pz_minus": ("pz_minus.png", "LHEPart_pz_minus"),
        "theta": ("theta.png", "LHEPart_theta"),
        "pt_plus": ("pt_plus.png", "LHEPart_pt_plus"),
        "pt_minus": ("pt_minus.png", "LHEPart_pt_minus"),
        "missing_energy": ("missing_energy.png", "missing_energy")
    }
    return mapping.get(plot_label, (f"{plot_label}.png", f"LHEPart_{plot_label}"))

def negative_log_likelihood(c, n_obs, sm_counts, lin, quad):
    val_c = c[0]

    sm_arr = np.array(sm_counts)
    lin_arr = np.array(lin)
    quad_arr = np.array(quad)
    obs_arr = np.array(n_obs)

    pred = sm_arr + val_c * lin_arr + (val_c ** 2) * quad_arr
    pred = np.maximum(pred, 1e-9)

    nll = np.sum(pred - obs_arr * np.log(pred))
    return nll

def extract_confidence_intervals(n_obs, sm_counts, lin, quad, best_c):
    min_nll = negative_log_likelihood([best_c], n_obs, sm_counts, lin, quad)

    c_scan = np.linspace(best_c - 100, best_c + 100, 30000)
    delta_nlls = []

    for ci in c_scan:
        nll_val = negative_log_likelihood([ci], n_obs, sm_counts, lin, quad)
        delta_nll2 = 2 * (nll_val - min_nll)
        delta_nlls.append(delta_nll2)

    delta_nlls = np.array(delta_nlls)

    idx_1s = np.where(delta_nlls <= 1.0)[0]
    idx_2s = np.where(delta_nlls <= 4.0)[0]

    sigma1 = (c_scan[idx_1s[0]], c_scan[idx_1s[-1]]) if len(idx_1s) > 0 else (np.nan, np.nan)
    sigma2 = (c_scan[idx_2s[0]], c_scan[idx_2s[-1]]) if len(idx_2s) > 0 else (np.nan, np.nan)

    return sigma1, sigma2


def plot_log_likelihood(n_obs, sm_counts, lin, quad, best_c, observable_name, kind_event, sigma2=None, sigma1=None):
    min_nll = negative_log_likelihood([best_c], n_obs, sm_counts, lin, quad)

    # --- SMART ZOOM ---
    if sigma2 is not None and not np.isnan(sigma2[0]) and not np.isnan(sigma2[1]):
        half_width = (sigma2[1] - sigma2[0]) / 2.0
        span = max(half_width * 1.3, 2.0)
    else:
        span = 10000.00

    c_min_scan = best_c - span
    c_max_scan = best_c + span
    n_points = 2000

    c_values = np.linspace(c_min_scan, c_max_scan, n_points)
    delta_nll2_values = []

    for ci in c_values:
        nll_val = negative_log_likelihood([ci], n_obs, sm_counts, lin, quad)
        delta_nll2 = 2 * (nll_val - min_nll)
        delta_nll2_values.append(delta_nll2)

    delta_nll2_values = np.array(delta_nll2_values)

    # --- INTERSECTION COORDINATES ---
    idx_1s = np.where(delta_nll2_values <= 1.0)[0]
    idx_2s = np.where(delta_nll2_values <= 4.0)[0]

    coord_1s_left = (c_values[idx_1s[0]], 1.0) if len(idx_1s) > 0 else (np.nan, np.nan)
    coord_1s_right = (c_values[idx_1s[-1]], 1.0) if len(idx_1s) > 0 else (np.nan, np.nan)
    coord_2s_left = (c_values[idx_2s[0]], 4.0) if len(idx_2s) > 0 else (np.nan, np.nan)
    coord_2s_right = (c_values[idx_2s[-1]], 4.0) if len(idx_2s) > 0 else (np.nan, np.nan)

    print(f"  [{observable_name}] 1-sigma (y=1): {coord_1s_left[0]:.3f}, {coord_1s_right[0]:.3f}")
    print(f"  [{observable_name}] 2-sigma (y=4): {coord_2s_left[0]:.3f}, {coord_2s_right[0]:.3f}")

    fig, ax = plt.subplots(figsize=(8, 6))

    curve_color = "royalblue"
    sigma1_color = "red"
    sigma2_color = "green"

    ax.plot(c_values, delta_nll2_values, label='$-2\\Delta\\ln L$', color=curve_color, lw=2.8)
    ax.axhline(1.0, color=sigma1_color, linestyle='--', lw=1.8, label='1-$\sigma$ (${\Delta}\\chi^2 = 1$)')
    ax.axhline(4.0, color=sigma2_color, linestyle='--', lw=1.8, label='2-$\sigma$ (${\Delta}\\chi^2 = 4$)')

    if not np.isnan(coord_1s_left[0]):
        ax.scatter([coord_1s_left[0], coord_1s_right[0]], [1.0, 1.0], color=sigma1_color, zorder=5, s=40)
    if not np.isnan(coord_2s_left[0]):
        ax.scatter([coord_2s_left[0], coord_2s_right[0]], [4.0, 4.0], color=sigma2_color, zorder=5, s=40)

    ax.set_xlabel(f'Wilson Coefficient $c_w$ ({observable_name})', fontsize=12, fontweight='medium')
    ax.set_ylabel('$-2\\Delta\\ln L$', fontsize=12, fontweight='medium')


    ax.set_title(f'FCC-ee ($\\sqrt{{s}} = 162$ GeV) — Scan: {observable_name}', fontsize=13, fontweight='bold', pad=15)
    coord_text = f"68% CL ($1\\sigma$): [{coord_1s_left[0]:.2f}, {coord_1s_right[0]:.2f}]\n95% CL ($2\\sigma$): [{coord_2s_left[0]:.2f}, {coord_2s_right[0]:.2f}]"
    props = dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#cccccc', alpha=0.9)
    ax.text(0.03, 0.95, coord_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=props)
    ax.set_ylim(-0.5, 6.0)
    ax.set_xlim(c_min_scan, c_max_scan)
    ax.grid(True, which='major', alpha=0.35, linestyle='-', color='#888888', linewidth=0.7)
    ax.grid(True, which='minor', alpha=0.15, linestyle='--', color='#aaaaaa', linewidth=0.5)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(4))
    ax.legend(loc='upper center', frameon=True, facecolor='#fdfdfd', edgecolor='#cccccc', fontsize=11)

    filename = os.path.join(output_dir, f"nll_scan_{observable_name}.png")
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Plot with fine grid saved: {filename}")

def main():
    label_plot = ["eta", "phi", "px", "py", "pz_plus", "pz_minus", "theta", "pt_plus", "pt_minus", "missing_energy"]

    with open(output_file, "w") as f_out:
        f_out.write("Observable\tBest_c\t1sigma_low\t1sigma_high\t2sigma_low\t2sigma_high\n")

        for i in label_plot:
            name = i
            print(f"\nProcessing observable: {name}")

            save_name, label_file = label(i)

            dat_sm, w_sm = open_root(file_sm, label_file)
            dat_smeft_pos, w_smeft_pos = open_root(file_smeft_pos, label_file)
            dat_smeft_neg, w_smeft_neg = open_root(file_smeft_neg, label_file)

            title_plot = title(i)

            sm_counts, smeft_pos_counts, smeft_neg_counts, bin_edges = get_histogram(
                dat_sm, w_sm, dat_smeft_pos, w_smeft_pos, dat_smeft_neg, w_smeft_neg, title_plot, save_name
            )

            lin, quad = solve_sistem(sm_counts, smeft_pos_counts, smeft_neg_counts)
            n_obs = sm_counts

            init_guess = [1.0]
            res = minimize(negative_log_likelihood, init_guess, args=(n_obs, sm_counts, lin, quad), method='L-BFGS-B')

            best_c = res.x[0]
            sigma1, sigma2 = extract_confidence_intervals(n_obs, sm_counts, lin, quad, best_c)

            print(f"  Best-fit c: {best_c:.4f}")
            print(f"  1-sigma: [{sigma1[0]:.4f}, {sigma1[1]:.4f}]")
            print(f"  2-sigma: [{sigma2[0]:.4f}, {sigma2[1]:.4f}]")

            f_out.write(f"{name}\t{best_c:.6f}\t{sigma1[0]:.6f}\t{sigma1[1]:.6f}\t{sigma2[0]:.6f}\t{sigma2[1]:.6f}\n")
            plot_log_likelihood(n_obs, sm_counts, lin, quad, best_c, name, sigma2)

    print(f"\nResults successfully saved to: {output_file}")
    print(f"All plots have been saved to: {output_dir}/")

if __name__ == "__main__":
    main()
