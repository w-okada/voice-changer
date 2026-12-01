; KageVox Studio for Windows — Nullsoft Scriptable Install System (NSIS) Installer.
;
; Installs per-user to %LOCALAPPDATA%\KageVox (writable without UAC Administrator
; elevation so RVC v2 character models, RMVPE, and ContentVec weights can cache
; cleanly into model_dir\ and pretrain\ on first launch).
;
; Includes full Nullsoft (NSIS) zlib/libpng, Modern UI 2, bzip2, and LZMA SDK
; license notices alongside the MIT application license.
;
; Build (from repo root, after `pyinstaller KageVox.spec`):
;   makensis /DVERSION=2.2.4.0 /DSOURCE_EXE=..\dist\KageVox.exe installer\KageVox.nsi

!include "MUI2.nsh"

!ifndef VERSION
  !define VERSION "2.0.0.0"
!endif
!ifndef SOURCE_EXE
  !define SOURCE_EXE "..\dist\KageVox.exe"
!endif
!ifndef VTUBER_EXE
  !define VTUBER_EXE "..\desktop\dist\KageVoxVtuberClient.exe"
!endif

Name "KageVox"
OutFile "..\dist\KageVoxSetup.exe"
Unicode true
SetCompressor /SOLID lzma
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\KageVox"
InstallDirRegKey HKCU "Software\KageVox" "InstallDir"

VIProductVersion "${VERSION}"
VIAddVersionKey "ProductName" "KageVox"
VIAddVersionKey "CompanyName" "KageVox Contributors"
VIAddVersionKey "FileDescription" "KageVox AI Voice & VTuber Studio Setup (Nullsoft NSIS)"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "MIT License; Installer built with Nullsoft Scriptable Install System (NSIS)"

!define MUI_ABORTWARNING
!define MUI_ICON "..\docs\favicon.ico"
!define MUI_UNICON "..\docs\favicon.ico"

!define MUI_WELCOMEPAGE_TITLE "Welcome to KageVox for Windows"
!define MUI_WELCOMEPAGE_TEXT "This wizard will install KageVox (Real-Time PyTorch/ONNX RVC v2 AI Character Voice Engine + 3D VRM, Live2D Cubism & 2.5D VTuber Studio) on your Windows PC.$\r$\n$\r$\nNo Administrator rights or pre-installed Python are required."

!define MUI_LICENSEPAGE_TEXT_TOP "Please review the KageVox MIT License and the Nullsoft Scriptable Install System (NSIS) licenses below before installing."
!define MUI_LICENSEPAGE_CHECKBOX

!define MUI_FINISHPAGE_RUN "$INSTDIR\KageVox.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Launch KageVox"
!define MUI_FINISHPAGE_RUN_WORKINGDIR "$INSTDIR"
!define MUI_FINISHPAGE_SHOWREADME "$INSTDIR\LICENSE-NULLSOFT.txt"
!define MUI_FINISHPAGE_SHOWREADME_TEXT "View Nullsoft (NSIS) & Open-Source Licenses"
!define MUI_FINISHPAGE_SHOWREADME_NOTCHECKED

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "INSTALLER-LICENSE.txt"
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Section "KageVox Studio & AI Voice Engine (required)" SEC_MAIN
  SectionIn RO
  SetOutPath "$INSTDIR"

  ; Install packaged Windows KageVox runtime
  File "/oname=KageVox.exe" "${SOURCE_EXE}"

  ; Install launcher helpers, virtual mic script, and complete MIT + Nullsoft (NSIS) license files
  File "KageVox-Studio.cmd"
  File "KageVox-LowEnd.cmd"
  File "..\setup_virtual_mic_windows.ps1"
  File "..\LICENSE"
  File "..\LICENSE-NOTICE"
  File "/oname=LICENSE-NULLSOFT.txt" "..\LICENSE-NULLSOFT"
  File "INSTALLER-LICENSE.txt"

  ; Optional native THA4 / Spout2 desktop companion if built alongside
  !if /FileExists "${VTUBER_EXE}"
    File "${VTUBER_EXE}"
  !endif

  WriteRegStr HKCU "Software\KageVox" "InstallDir" "$INSTDIR"
  WriteUninstaller "$INSTDIR\Uninstall.exe"

  CreateDirectory "$SMPROGRAMS\KageVox"
  CreateShortcut "$SMPROGRAMS\KageVox\KageVox.lnk" "$INSTDIR\KageVox.exe" "" "$INSTDIR\KageVox.exe" 0 SW_SHOWNORMAL "" "Launch KageVox AI Voice & VTuber Studio" "$INSTDIR"
  CreateShortcut "$SMPROGRAMS\KageVox\KageVox (Low-End PC Mode).lnk" "$INSTDIR\KageVox-LowEnd.cmd" "" "$INSTDIR\KageVox.exe" 0 SW_SHOWNORMAL "" "Launch KageVox optimized for Low-End CPUs, 4 GB RAM & Integrated Graphics" "$INSTDIR"
  CreateShortcut "$SMPROGRAMS\KageVox\Nullsoft & Open-Source Licenses.lnk" "notepad.exe" "$\"$INSTDIR\LICENSE-NULLSOFT.txt$\"" "" 0 SW_SHOWNORMAL "" "View Nullsoft (NSIS) and Open-Source License Notices" "$INSTDIR"
  CreateShortcut "$SMPROGRAMS\KageVox\Uninstall KageVox.lnk" "$INSTDIR\Uninstall.exe"

  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\KageVox" "DisplayName" "KageVox"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\KageVox" "UninstallString" "$\"$INSTDIR\Uninstall.exe$\""
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\KageVox" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\KageVox" "DisplayIcon" "$INSTDIR\KageVox.exe"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\KageVox" "Publisher" "KageVox Contributors"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\KageVox" "DisplayVersion" "${VERSION}"
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\KageVox" "NoModify" 1
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\KageVox" "NoRepair" 1
SectionEnd

Section "Desktop shortcut" SEC_DESKTOP
  CreateShortcut "$DESKTOP\KageVox.lnk" "$INSTDIR\KageVox.exe" "" "$INSTDIR\KageVox.exe" 0 SW_SHOWNORMAL "" "Launch KageVox AI Voice & VTuber Studio" "$INSTDIR"
SectionEnd

Section "Windows Virtual Microphone Helper shortcut" SEC_VMIC
  CreateDirectory "$SMPROGRAMS\KageVox"
  CreateShortcut "$SMPROGRAMS\KageVox\Setup Virtual Microphone (VB-Cable).lnk" "powershell.exe" "-ExecutionPolicy Bypass -File $\"$INSTDIR\setup_virtual_mic_windows.ps1$\"" "$INSTDIR\KageVox.exe" 0 SW_SHOWNORMAL "" "Configure VB-Cable Virtual Mic for Discord, OBS & VTube Studio" "$INSTDIR"
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${SEC_MAIN} "KageVox Windows AI Voice Engine (PyTorch/DirectML/CUDA RVC v2), Unified VTuber Studio, and MIT + Nullsoft (NSIS) license files."
  !insertmacro MUI_DESCRIPTION_TEXT ${SEC_DESKTOP} "Create a KageVox shortcut on your Windows Desktop."
  !insertmacro MUI_DESCRIPTION_TEXT ${SEC_VMIC} "Add a Start Menu helper to set up VB-Cable Virtual Microphone routing for Discord, OBS, and VRChat."
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Section "Uninstall"
  Delete "$INSTDIR\KageVox.exe"
  Delete "$INSTDIR\KageVoxVtuberClient.exe"
  Delete "$INSTDIR\KageVox-Studio.cmd"
  Delete "$INSTDIR\KageVox-LowEnd.cmd"
  Delete "$INSTDIR\setup_virtual_mic_windows.ps1"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\LICENSE-NOTICE"
  Delete "$INSTDIR\LICENSE-NULLSOFT.txt"
  Delete "$INSTDIR\INSTALLER-LICENSE.txt"
  Delete "$INSTDIR\Uninstall.exe"
  ; Downloaded RVC character models (model_dir\) and pretrained weights (pretrain\)
  ; are intentionally preserved so upgrading does not re-download large checkpoints.
  RMDir "$INSTDIR"

  Delete "$SMPROGRAMS\KageVox\KageVox.lnk"
  Delete "$SMPROGRAMS\KageVox\KageVox (Low-End PC Mode).lnk"
  Delete "$SMPROGRAMS\KageVox\Setup Virtual Microphone (VB-Cable).lnk"
  Delete "$SMPROGRAMS\KageVox\Nullsoft & Open-Source Licenses.lnk"
  Delete "$SMPROGRAMS\KageVox\Uninstall KageVox.lnk"
  RMDir "$SMPROGRAMS\KageVox"
  Delete "$DESKTOP\KageVox.lnk"
  Delete "$DESKTOP\KageVox Studio.lnk"

  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\KageVox"
  DeleteRegKey HKCU "Software\KageVox"
SectionEnd
