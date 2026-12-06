# Creates the public GitHub repository, pushes main + tag v1.0.0 and creates the release.
# Run from this folder in PowerShell:  .\publish_to_github.ps1
$ErrorActionPreference = "Stop"
gh repo create sandlerleon/interstellar-feasibility --public --description "Coupled feasibility model for antimatter-assisted and directed-energy interstellar light-sail missions (JBIS)" --source . --remote origin
if ($LASTEXITCODE -ne 0) { throw "gh repo create failed" }
git remote set-url origin https://github.com/sandlerleon/interstellar-feasibility.git
git push -u origin main
if ($LASTEXITCODE -ne 0) { throw "git push failed" }
git push origin --tags
gh release create v1.0.0 --title "v1.0.0" --notes "Code, results, figures and manuscript builder for 'Feasibility Boundaries of Antimatter-Assisted Interstellar Light-Sail Missions'."
