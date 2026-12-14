Extra root certificates for the Docker image.

Put a PEM file ending in .crt here if HTTPS from inside the container fails with
CERTIFICATE_VERIFY_FAILED, which happens when antivirus or a company proxy inspects
HTTPS (Norton, Avast, Zscaler and others). The image trusts every *.crt in this folder,
for pip during the build and for the app's own requests at run time.
*.crt files are git-ignored: they belong to one machine.

Windows, export a root by name (PowerShell):
  $c = Get-ChildItem Cert:\LocalMachine\Root | Where-Object Subject -like "*Norton*" | Select-Object -First 1
  "-----BEGIN CERTIFICATE-----`n" + [Convert]::ToBase64String($c.RawData, 'InsertLineBreaks') + "`n-----END CERTIFICATE-----" | Set-Content -Encoding ascii certs\proxy-root.crt
