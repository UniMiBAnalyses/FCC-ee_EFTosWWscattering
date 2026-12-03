import uproot
import ROOT
import awkward as ak
import sys
import os
import numpy as np
from scipy.stats import wasserstein_distance

file_sm = sys.argv[1]
file_smeft = sys.argv[2]
file_output = sys.argv[3]  # Text file for the report
output = sys.argv[4]       # Folder where plots are saved
kind_event = int(sys.argv[5])


def open_root(file, label_file):
    with uproot.open(file) as f:
        events = f["Events"]
        print(events.keys())
        w = events["Weight_weight"].array()
        pdg_ids = events["LHEPart_pdgId"].array()

        if label_file in ["LHEPart_eta", "LHEPart_phi", "LHEPart_theta"]:
            # Difference between the two final-state vector bosons
            x = events[label_file].array()
            x_w_plus = x[pdg_ids == 24][:, -1]
            x_w_minus = x[pdg_ids == -24][:, -1]
            datas = np.abs(x_w_plus - x_w_minus)

        elif label_file == "missing_energy":
            # Missing energy = sum of the final-state neutrino energies
            px = events["LHEPart_px"].array()
            py = events["LHEPart_py"].array()
            pz = events["LHEPart_pz"].array()
            is_neutrino = (abs(pdg_ids) == 12) | (abs(pdg_ids) == 14) | (abs(pdg_ids) == 16)
            energy_neutrinos = np.sqrt(px**2 + py**2 + pz**2)
            datas = ak.sum(energy_neutrinos[is_neutrino], axis=1)

        elif label_file.endswith("_plus"):
            base_var = label_file.replace("_plus", "")
            x = events[base_var].array()
            datas = x[pdg_ids == 24][:, -1]

        elif label_file.endswith("_minus"):
            base_var = label_file.replace("_minus", "")
            x = events[base_var].array()
            datas = x[pdg_ids == -24][:, -1]

        else:
            x = events[label_file].array()
            datas = x[(pdg_ids == 24) | (pdg_ids == -24)][:, -1]

        return datas, w


def find_bin(x_sm, x_smeft):
    x_min = float(min(np.min(x_sm), np.min(x_smeft)))
    x_max = float(max(np.max(x_sm), np.max(x_smeft)))
    return x_max, x_min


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
        "pz_incoming": "p_{z} e incoming; p_{z} [GeV]; Events",
    }
    return titles.get(label_name, f"{label_name}; {label_name}; Events")


def plot_histogram(x_sm, w_sm, x_smeft, w_smeft, title_str, save_name,
                   kind_event, luminosity):
    M, m = find_bin(x_sm, x_smeft)
    bins = 30

    ROOT.gStyle.SetOptStat(0)
    ROOT.gStyle.SetPaintTextFormat("4.2f")

    # Create histograms
    h_sm = ROOT.TH1F("h_sm", "", bins, m, M)
    h_smeft = ROOT.TH1F("h_smeft", "", bins, m, M)

    h_sm.SetDirectory(0)
    h_smeft.SetDirectory(0)

    # Titles and axes
    h_sm.SetXTitle(title_str.split(";")[1].strip())
    h_sm.SetYTitle(title_str.split(";")[2].strip())

    h_sm.GetXaxis().SetTitleSize(0.045)
    h_sm.GetYaxis().SetTitleSize(0.045)
    h_sm.GetXaxis().SetLabelSize(0.04)
    h_sm.GetYaxis().SetLabelSize(0.04)
    h_sm.GetXaxis().SetTitleOffset(1.2)
    h_sm.GetYaxis().SetTitleOffset(1.4)

    h_sm.Sumw2()
    h_smeft.Sumw2()

    for i, w_i in zip(x_sm, w_sm):
        h_sm.Fill(i, w_i)
    for u, w_u in zip(x_smeft, w_smeft):
        h_smeft.Fill(u, w_u)

    # Extra top margin to avoid overlaps
    max_y = max(h_sm.GetMaximum(), h_smeft.GetMaximum()) * 1.55
    h_sm.SetMaximum(max_y)
    h_sm.SetMinimum(0)

    # --- STYLE ---
    color_sm = ROOT.kAzure - 7         
    h_sm.SetLineColor(color_sm)
    h_sm.SetFillColorAlpha(color_sm, 0.15)
    h_sm.SetLineWidth(2)

    color_smeft = ROOT.kRed + 2   
    h_smeft.SetLineColor(color_smeft)
    h_smeft.SetLineWidth(2)
    h_smeft.SetFillStyle(0)             # no fill

    c = ROOT.TCanvas("c", "canvas", 800, 600)
    ROOT.gPad.SetLeftMargin(0.15)
    ROOT.gPad.SetRightMargin(0.08)
    ROOT.gPad.SetTopMargin(0.08)
    ROOT.gPad.SetBottomMargin(0.14)
    ROOT.gPad.SetTickx(1)
    ROOT.gPad.SetTicky(1)

    h_sm.Draw("HIST")
    h_smeft.Draw("HIST SAME")

    total_sm_events = sum(w_sm)
    total_smeft_events = sum(w_smeft)

    # --- LEGEND ---
    leg = ROOT.TLegend(0.52, 0.76, 0.90, 0.90)
    leg.SetBorderSize(1)
    leg.SetFillColor(ROOT.kWhite)
    leg.SetFillStyle(1001)  
    leg.SetTextFont(42)
    leg.SetTextSize(0.030)
    leg.AddEntry(h_sm, f"Standard Model (N_{{exp}} = {total_sm_events:.1f})", "f")
    leg.AddEntry(h_smeft, f"SMEFT c = 10 (N_{{exp}} = {total_smeft_events:.1f})", "l")
    leg.Draw()

    latex = ROOT.TLatex()
    latex.SetNDC()

    # Text information on the left
    latex.SetTextSize(0.036)
    latex.SetTextFont(62)
    latex.DrawLatex(0.18, 0.88, "FCC-ee simulation")

    sqrt_s = kind_event * 2  # GeV
    L_fb = luminosity * 1e-3  # pb^-1 -> fb^-1
    latex.SetTextSize(0.030)
    latex.SetTextFont(42)
    latex.DrawLatex(0.18, 0.83, f"#sqrt{{s}} = {sqrt_s:.0f} GeV")
    latex.DrawLatex(0.18, 0.79, f"L = {L_fb:.1f} fb^{{-1}}")

    val_sm = sum(w_sm) / len(w_sm) if len(w_sm) > 0 else 0
    val_smeft = sum(w_smeft) / len(w_smeft) if len(w_smeft) > 0 else 0

    latex.DrawLatex(0.18, 0.74, f"#sigma_{{SM}} = {val_sm:.3f} pb")
    latex.DrawLatex(0.18, 0.70, f"#sigma_{{SMEFT}} = {val_smeft:.3f} pb")

    filename = os.path.join(output, save_name)
    c.SaveAs(filename)
    c.Close()

    return h_sm, h_smeft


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
        "missing_energy": ("missing_energy.png", "missing_energy"),
    }
    return mapping.get(plot_label, (f"{plot_label}.png", f"LHEPart_{plot_label}"))


def get_luminosity(kind_event):
    if kind_event == 81:
        L = 20 * 1e6  # pb^-1
    elif kind_event == 120:
        L = 10.8 * 1e6  # pb^-1
    elif kind_event == 175:
        L = 3.1 * 1e6  # pb^-1
    else:
        raise ValueError(f"Invalid energy: {kind_event}. Choose 81, 120 or 175.")

    print(f"Luminosity set to: {L} pb^-1")
    return L


def main():
    label_plot = ["eta", "phi", "px", "py", "pz_plus", "pz_minus",
                  "theta", "pt_plus", "pt_minus", "missing_energy"]
    print("Variables to analyse:", label_plot)
    L = get_luminosity(kind_event)

    with open(file_output, "w") as f:
        f.write("========================================================\n")
        f.write("   SUMMARY REPORT: KOLMOGOROV-SMIRNOV and WASSERSTEIN TESTS\n")
        f.write("========================================================\n\n")

        for i in label_plot:
            save_name, label_file = label(i)

            dat_sm, w_sm = open_root(file_sm, label_file)
            dat_smeft, w_smeft = open_root(file_smeft, label_file)

            N_sm = len(dat_sm)
            N_smeft = len(dat_smeft)
            print(f"Variable {i} -> N_sm: {N_sm}, N_smeft: {N_smeft}")

            w_sm_ev = [(w / len(w_sm)) * L for w in w_sm]
            w_smeft_ev = [(w / len(w_smeft)) * L for w in w_smeft]

            title_plot = title(i)
            h_sm, h_smeft = plot_histogram(
                dat_sm, w_sm_ev, dat_smeft, w_smeft_ev,
                title_plot, save_name, kind_event, L
            )

            # Statistical tests
            p_value = h_sm.KolmogorovTest(h_smeft)
            distanza_D = h_sm.KolmogorovTest(h_smeft, "D")

            np_sm = ak.to_numpy(ak.flatten(dat_sm, axis=None))
            np_smeft = ak.to_numpy(ak.flatten(dat_smeft, axis=None))
            w = wasserstein_distance(np_sm, np_smeft)

            # Write report to file
            f.write(f"--- Variable: {i} ---\n")
            f.write(f"  Maximum distance (D): {distanza_D:.5f}\n")
            f.write(f"  Test p-value:         {p_value:.5f}\n")
            f.write(f"  Wasserstein distance: {w:.5f}\n")

            if p_value < 0.05:
                f.write("  -> significant statistical discrepancy found!\n")
            else:
                f.write("  -> the two distributions are compatible according to Kolmogorov\n")
            f.write("-" * 56 + "\n\n")

    print(f"\n[INFO] Report successfully saved to '{file_output}'")


if __name__ == "__main__":
    main()
