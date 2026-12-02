# Contributing to Diffusion Forge (`diffusion-forge`)

Thank you for your interest in contributing to `diffusion-forge`.

## Multi-Licensing & Contributor License Agreement (CLA)

Because `diffusion-forge` is licensed under the **GNU Affero General Public License v3.0 (AGPLv3)** alongside the **Diffusion Forge Commercial License** ([COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md)) and **Diffusion Forge Resell Commercial License** ([RESELL_COMMERCIAL_LICENSE.md](RESELL_COMMERCIAL_LICENSE.md)), the project maintainer (Daniel Elliott / Barrer Software) must hold sufficient rights to distribute all contributions under both open-source and commercial/resale licenses.

By submitting a pull request, patch, issue attachment, or other contribution to this repository, you certify and agree that:

1. **Originality & Authority:** Your contribution is your original creation (or you have full legal authority from your employer/rights holder to submit it under these terms).
2. **Perpetual Multi-Licensing Grant:** You grant **Daniel Elliott** and **Barrer Software** (and successors/assigns) a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable copyright and patent license to reproduce, prepare derivative works of, publicly display, publicly perform, sublicense, and distribute your contribution under **both** GNU AGPLv3 and the Diffusion Forge Commercial / Resell Commercial Licenses (or any future open-source or commercial license chosen for `diffusion-forge`).
3. **No Obligation of Inclusion:** Submission does not obligate the maintainer to merge or include the contribution.

If you do not wish to grant these rights, please do not submit contributions to this repository.

## Development & Verification Standards

Before opening a pull request:

1. Ensure the solution builds cleanly on `.NET 10` (`dotnet build -c Release`) with zero new warnings and zero external NuGet dependencies introduced into `DiffusionForge.Core` without explicit approval.
2. Run the full built-in verification suite:
   ```bash
   dotnet run -c Release -- test
   ```
3. Verify all emitted Python training/inference modules pass `python3 -m py_compile`.
4. Never introduce third-party code with incompatible licenses without explicit maintainer approval and attribution in [NOTICE](NOTICE).
