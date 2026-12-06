# -*- coding: utf-8 -*-
"""Cover letter for JBIS (Word; the PDF is converted from it). python manuscript/src/build_cover_letter.py"""
import os
from docx import Document
from docx.shared import Pt, Inches

OUT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
d = Document()
st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11); st.paragraph_format.space_after = Pt(6)
for s in d.sections:
    s.left_margin = s.right_margin = Inches(1.0); s.top_margin = s.bottom_margin = Inches(0.9)
for t in ("Leon Sandler", "Independent Researcher, Northbrook, Illinois 60062, USA", "sandler.leon@gmail.com   ORCID 0009-0007-4584-808X", "6 December 2026", "",
          "The Editor", "Journal of the British Interplanetary Society", ""):
    d.add_paragraph(t)
p = d.add_paragraph(); r = p.add_run('Submission of a paper: "Feasibility Boundaries of Antimatter-Assisted Interstellar Light-Sail Missions"'); r.bold = True
for t in (
    "Dear Editor,",
    "I submit the enclosed paper for consideration in the Journal of the British Interplanetary Society. It asks under which physical and technological "
    "conditions an interstellar light-sail mission powered by an exotic energy source and braked at the target star can be physically consistent, and "
    "answers it with a coupled computational model rather than separate subsystem checks.",
    "The paper compares five architectures that share one mission requirement: a Saturn-sourced antimatter laser, a ground-based directed-energy array, "
    "a capture-constrained sail, a space-based array with energy storage and a distributed chain of optical stations. It uses relativistic "
    "photon-momentum transfer with diffraction-limited interception (validated against direct integration), a photogravitational capture bound "
    "calibrated to published trajectory results, a conservation-consistent antimatter energy account, conditional antiproton source-loss scenarios and "
    "conduction and creep limits for an icy-moon facility, and expresses every constraint as a normalised margin that identifies the limiting "
    "subsystem. Three hypotheses were stated in advance; all three are supported, H3 only under stated conditions.",
    "The work is a substantially revised and retargeted version of a manuscript that Advances in Space Research did not accept. The revision corrects "
    "the light-sail energy model and the antimatter energy accounting that the reviewers identified as incorrect, replaces an unjustified Earth-to-Saturn "
    "extrapolation by conditional source-loss scenarios, adds the icy-moon thermal and geomechanical analysis, couples all subsystems and compares "
    "alternative architectures.",
    "Code, results and tests are openly available (GitHub release v1.0.0, archived on Zenodo, DOI 10.5281/zenodo.24900564); the manuscript itself has not "
    "been posted as a preprint. The paper has not been presented at a conference and is not under consideration elsewhere. I am the sole author, have "
    "no conflict of interest and received no funding. A generative AI tool (Claude, Anthropic) assisted with code, figures and language editing, as "
    "acknowledged in the paper; I take full responsibility for the content. I would prefer the free (Green) publication route.",
    "Because the subject is specialised, two potential referees from different organisations, working on directed-energy propulsion and on light-sail "
    "trajectories, could be suggested on request; I have not contacted anyone.",
    "Thank you for considering the paper.", "Yours sincerely,", "Leon Sandler"):
    d.add_paragraph(t)
d.core_properties.author = "Leon Sandler"; d.core_properties.title = "Cover letter"
d.save(os.path.join(OUT, "SANDLER_V01_cover_letter.docx")); print("cover letter saved")
