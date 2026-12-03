import uproot
import ROOT
import awkward as ak
import sys 
import os
import numpy as np

file_sm = sys.argv[1]
file_smeft_int = sys.argv[2]
file_smeft_quad = sys.argv[3]
file_smeft = sys.argv[4]
output = sys.argv[5]

def open_root(file, label_file):
    with uproot.open(file) as f: 
        events = f["Events"] 
        print(events.keys())
        w = events["Weight_weight"].array()
        pdg_ids = events["LHEPart_pdgId"].array()

        if label_file in ["LHEPart_eta", "LHEPart_phi", "LHEPart_theta"]: 
            # Differences between the angular variables of the final W bosons
            x = events[label_file].array()
            x_w_plus = x[pdg_ids == 24][:, -1]
            x_w_minus = x[pdg_ids == -24][:, -1]
            datas = np.abs(x_w_plus - x_w_minus) 
            
        elif label_file == "missing_energy":
            # Computing the missing energy
            px = events["LHEPart_px"].array()
            py = events["LHEPart_py"].array()
            pz = events["LHEPart_pz"].array()
            is_neutrino = (abs(pdg_ids) == 12) | (abs(pdg_ids) == 14) | (abs(pdg_ids) == 16)
            energy_neutrinos = np.sqrt(px**2 + py**2 + pz**2)
            datas = ak.sum(energy_neutrinos[is_neutrino], axis=1)
            
        elif label_file.endswith("_plus"):
            #Selecting W+
            base_var = label_file.replace("_plus", "")
            x = events[base_var].array()
            datas = x[pdg_ids == 24][:, -1]
            
        elif label_file.endswith("_minus"):
            #Selecting W-
            base_var = label_file.replace("_minus", "")
            x = events[base_var].array()
            datas = x[pdg_ids == -24][:, -1]
            
        else: 
            x = events[label_file].array()
            datas = x[(pdg_ids == 24) | (pdg_ids == -24)][:, -1] 
            
        return datas, w

def find_bin(x_sm, x_smeft, x_smeft_quad, x_smeft_int):
    x_min = float(min(np.min(x_sm), np.min(x_smeft), np.min(x_smeft_quad), np.min(x_smeft_int)))
    x_max = float(max(np.max(x_sm), np.max(x_smeft), np.max(x_smeft_quad), np.max(x_smeft_int)))
    return x_max, x_min

def title(label_name):
    titles = {
        "eta": "#Delta#eta W bosons; #Delta#eta; Normalized Events",
        "theta": "#Delta#theta W bosons; #Delta#theta; Normalized Events",
        "phi": "#Delta#varphi W bosons; #Delta#varphi; Normalized Events",
        "pt": "p_{T} W bosons; p_{T} [GeV]; Normalized Events",
        "pt_plus": "p_{T} W^{+} boson; p_{T} [GeV]; Normalized Events",
        "pt_minus": "p_{T} W^{-} boson; p_{T} [GeV]; Normalized Events",
        "px": "p_{x} W bosons; p_{x} [GeV]; Normalized Events",
        "py": "p_{y} W bosons; p_{y} [GeV]; Normalized Events",
        "pz": "p_{z} W bosons; p_{z} [GeV]; Normalized Events",
        "pz_plus": "p_{z} W^{+} boson; p_{z} [GeV]; Normalized Events",
        "pz_minus": "p_{z} W^{-} boson; p_{z} [GeV]; Normalized Events",
        "missing_energy": "Missing Energy (E_{miss}); E_{miss} [GeV]; Normalized Events",
        "pz_incoming": "p_{z} e incoming; p_{z} [GeV]; Normalized Events"
    }
    return titles.get(label_name, f"{label_name}; {label_name}; Normalized Events")

def plot_histogram(x_sm, w_sm, x_smeft_int, w_smeft_int, x_smeft_quad, w_smeft_quad, x_smeft, w_smeft, title_str, save_name):
    M, m = find_bin(x_sm, x_smeft, x_smeft_quad, x_smeft_int)
    bins = 30

    ROOT.gStyle.SetOptStat(0)
    
    h_sm = ROOT.TH1F("h_sm", "", bins, m, M)
    h_smeft_int = ROOT.TH1F("h_smeft_int", "", bins, m, M)
    h_smeft_quad = ROOT.TH1F("h_smeft_quad", "", bins, m, M)
    h_smeft = ROOT.TH1F("h_smeft", "", bins, m, M)
    

    h_sm.SetDirectory(0)
    h_smeft_int.SetDirectory(0)
    h_smeft_quad.SetDirectory(0)
    h_smeft.SetDirectory(0)

    h_sm.SetXTitle(title_str.split(";")[1].strip())
    h_sm.SetYTitle(title_str.split(";")[2].strip())
    
    h_sm.GetXaxis().SetTitleSize(0.045)
    h_sm.GetYaxis().SetTitleSize(0.045)
    h_sm.GetXaxis().SetLabelSize(0.04)
    h_sm.GetYaxis().SetLabelSize(0.04)
    h_sm.GetXaxis().SetTitleOffset(1.2)
    h_sm.GetYaxis().SetTitleOffset(1.4)

    h_sm.Sumw2()
    h_smeft_int.Sumw2()
    h_smeft_quad.Sumw2()
    h_smeft.Sumw2()


    for i, w_i in zip(x_sm, w_sm): 
        h_sm.Fill(i, w_i)
    for j, w_j in zip(x_smeft_int, w_smeft_int):
        h_smeft_int.Fill(j, w_j)
    for k, w_k in zip(x_smeft_quad, w_smeft_quad):
        h_smeft_quad.Fill(k, w_k)
    for u, w_u in zip(x_smeft, w_smeft):
        h_smeft.Fill(u, w_u)

    for h in [h_sm, h_smeft_int, h_smeft_quad, h_smeft]:
        integral = h.Integral()
        if integral != 0:
            h.Scale(1.0 / integral)


    max_y = max(h_sm.GetMaximum(), h_smeft_int.GetMaximum(), h_smeft_quad.GetMaximum(), h_smeft.GetMaximum()) * 1.35
    h_sm.SetMaximum(max_y)
    h_sm.SetMinimum(0)

 
    h_sm.SetLineColor(ROOT.kOrange - 9)
    h_sm.SetLineWidth(0)
    h_sm.SetFillColor(ROOT.kOrange - 9)
    h_sm.SetFillColorAlpha(ROOT.kOrange - 9, 0.35)

    h_smeft_int.SetLineColor(ROOT.kRed + 2)
    h_smeft_int.SetLineWidth(2)

    h_smeft_quad.SetLineColor(ROOT.kBlue)
    h_smeft_quad.SetLineWidth(2)

    h_smeft.SetLineColor(ROOT.kGreen + 2)
    h_smeft.SetLineWidth(2)
    h_smeft.SetLineStyle(2)

    c = ROOT.TCanvas("c", "canvas", 800, 600)
    ROOT.gPad.SetLeftMargin(0.15)
    ROOT.gPad.SetRightMargin(0.08)
    ROOT.gPad.SetTopMargin(0.08)
    ROOT.gPad.SetBottomMargin(0.14)
    ROOT.gPad.SetTickx(1)
    ROOT.gPad.SetTicky(1)

    h_sm.Draw("HIST")
    h_smeft_int.Draw("HIST SAME")
    h_smeft_quad.Draw("HIST SAME")
    h_smeft.Draw("HIST SAME")

    leg = ROOT.TLegend(0.58, 0.70, 0.90, 0.90)
    leg.SetBorderSize(1)
    leg.SetFillColor(ROOT.kWhite)
    leg.SetFillStyle(1001)  
    leg.SetTextFont(42)
    leg.SetTextSize(0.030)
    leg.AddEntry(h_sm, "Standard Model", "f")
    leg.AddEntry(h_smeft, "SMEFT tot", "l")
    leg.AddEntry(h_smeft_int, "SMEFT interaction", "l")
    leg.AddEntry(h_smeft_quad, "SMEFT quad", "l")
    leg.Draw()


    latex = ROOT.TLatex()
    latex.SetNDC()
    latex.SetTextSize(0.038)
    latex.SetTextFont(62)
    latex.DrawLatex(0.18, 0.88, "FCC-ee simulation")

    filename = os.path.join(output, save_name)
    c.SaveAs(filename)
    c.Close()

def label(plot_label): 
    mapping = {
        "eta": ("eta.png", "LHEPart_eta"),
        "phi": ("phi.png", "LHEPart_phi"),
        "px": ("px.png", "LHEPart_px"),
        "py": ("py.png", "LHEPart_py"),
        "pz": ("pz.png", "LHEPart_pz"),
        "pz_plus": ("pz_plus.png", "LHEPart_pz_plus"),
        "pz_minus": ("pz_minus.png", "LHEPart_pz_minus"),
        "theta": ("theta.png", "LHEPart_theta"),
        "pt": ("pt.png", "LHEPart_pt"),
        "pt_plus": ("pt_plus.png", "LHEPart_pt_plus"),
        "pt_minus": ("pt_minus.png", "LHEPart_pt_minus"),
        "missing_energy": ("missing_energy.png", "missing_energy")
    }
    return mapping.get(plot_label, (f"{plot_label}.png", f"LHEPart_{plot_label}"))

def main():
    label_plot = ["eta", "phi", "px", "py", "pz", "pz_plus", "pz_minus", "theta", "pt", "pt_plus", "pt_minus", "missing_energy"]
    print("Variabili da analizzare:", label_plot)
    
    for i in label_plot:
        save_name, label_file = label(i)

        dat_sm, w_sm = open_root(file_sm, label_file)
        dat_smeft_int, w_smeft_int = open_root(file_smeft_int, label_file)
        dat_smeft_quad, w_smeft_quad = open_root(file_smeft_quad, label_file)
        dat_smeft, w_smeft = open_root(file_smeft, label_file)

        title_plot = title(i)
        plot_histogram(dat_sm, w_sm, dat_smeft_int, w_smeft_int, dat_smeft_quad, w_smeft_quad, dat_smeft, w_smeft, title_plot, save_name)
    
if __name__ == "__main__":
    if len(sys.argv) < 6:
        print("Error: arguments missing")
        print("Usage: python3 python_script.py file_sm.root file_smeft_int.root file_smeft_quad.root file_smeft.root output_dir")
        sys.exit(1)
    
    main()
