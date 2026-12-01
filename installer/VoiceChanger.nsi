; VoiceChanger / KageVox Studio NSIS installer (Nullsoft Scriptable Install System).
;
; Installs per-user to %LOCALAPPDATA%\VoiceChanger, not Program Files, so the app
; can write downloaded RVC v2 character weights and pretrained models without UAC
; Administrator elevation.
;
; Includes the full Nullsoft Scriptable Install System (NSIS) zlib/libpng, Modern UI 2,
; bzip2, and LZMA SDK license notices alongside the MIT license.
;
; Build (from repo root, after `pyinstaller VoiceChanger.spec`):
;   makensis /DVERSION=2.2.4.0 /DSOURCE_EXE=..\dist\VoiceChanger.exe installer\VoiceChanger.nsi

!include "MUI2.nsh"

!ifndef VERSION
  !define VERSION "0.0.0.0"
!endif
!ifndef SOURCE_EXE
  !define SOURCE_EXE "..\dist\VoiceChanger.exe"
!endif

Name "KageVox VoiceChanger"
OutFile "..\dist\VoiceChangerSetup.exe"
Unicode true
SetCompressor /SOLID lzma
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\VoiceChanger"
InstallDirRegKey HKCU "Software\VoiceChanger" "InstallDir"

VIProductVersion "${VERSION}"
VIAddVersionKey "ProductName" "KageVox VoiceChanger"
VIAddVersionKey "FileDescription" "KageVox VoiceChanger Setup (Nullsoft NSIS)"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "MIT License; Installer built with Nullsoft Scriptable Install System (NSIS)"

!define MUI_ABORTWARNING
!define MUI_ICON "..\docs\favicon.ico"
!define MUI_UNICON "..\docs\favicon.ico"

!define MUI_LICENSEPAGE_TEXT_TOP "Please review the Application MIT License and Nullsoft Scriptable Install System (NSIS) licenses below."
!define MUI_LICENSEPAGE_CHECKBOX

!define MUI_FINISHPAGE_RUN "$INSTDIR\VoiceChanger.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Launch KageVox Studio"
!define MUI_FINISHPAGE_RUN_WORKINGDIR "$INSTDIR"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "INSTALLER-LICENSE.txt"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Section "KageVox VoiceChanger (required)" SEC_MAIN
  SectionIn RO
  SetOutPath "$INSTDIR"
  File "${SOURCE_EXE}"
  File "KageVox-Studio.cmd"
  File "..\setup_virtual_mic_windows.ps1"
  File "..\LICENSE"
  File "..\LICENSE-NOTICE"
  File "/oname=LICENSE-NULLSOFT.txt" "..\LICENSE-NULLSOFT"
  File "INSTALLER-LICENSE.txt"

  WriteRegStr HKCU "Software\VoiceChanger" "InstallDir" "$INSTDIR"
  WriteUninstaller "$INSTDIR\Uninstall.exe"

  CreateDirectory "$SMPROGRAMS\VoiceChanger"
  CreateShortcut "$SMPROGRAMS\VoiceChanger\KageVox Studio.lnk" "$INSTDIR\VoiceChanger.exe" "" "$INSTDIR\VoiceChanger.exe" 0 SW_SHOWNORMAL "" "Launch KageVox Studio & AI Voice Changer" "$INSTDIR"
  CreateShortcut "$SMPROGRAMS\VoiceChanger\VoiceChanger.lnk" "$INSTDIR\VoiceChanger.exe" "" "$INSTDIR\VoiceChanger.exe" 0 SW_SHOWNORMAL "" "" "$INSTDIR"
  CreateShortcut "$SMPROGRAMS\VoiceChanger\Nullsoft & Open-Source Licenses.lnk" "notepad.exe" "$\"$INSTDIR\LICENSE-NULLSOFT.txt$\"" "" 0 SW_SHOWNORMAL "" "" "$INSTDIR"
  CreateShortcut "$SMPROGRAMS\VoiceChanger\Uninstall.lnk" "$INSTDIR\Uninstall.exe"

  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\VoiceChanger" "DisplayName" "KageVox VoiceChanger"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\VoiceChanger" "UninstallString" "$\"$INSTDIR\Uninstall.exe$\""
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\VoiceChanger" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\VoiceChanger" "DisplayIcon" "$INSTDIR\VoiceChanger.exe"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\VoiceChanger" "Publisher" "KageVox & VoiceChanger contributors"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\VoiceChanger" "DisplayVersion" "${VERSION}"
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\VoiceChanger" "NoModify" 1
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\VoiceChanger" "NoRepair" 1
SectionEnd

Section "Desktop shortcut" SEC_DESKTOP
  CreateShortcut "$DESKTOP\KageVox Studio.lnk" "$INSTDIR\VoiceChanger.exe" "" "$INSTDIR\VoiceChanger.exe" 0 SW_SHOWNORMAL "" "" "$INSTDIR"
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${SEC_MAIN} "The KageVox VoiceChanger Windows application, Studio UI, and MIT + Nullsoft (NSIS) licenses."
  !insertmacro MUI_DESCRIPTION_TEXT ${SEC_DESKTOP} "Add a KageVox Studio shortcut to the Desktop."
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Section "Uninstall"
  Delete "$INSTDIR\VoiceChanger.exe"
  Delete "$INSTDIR\KageVox-Studio.cmd"
  Delete "$INSTDIR\setup_virtual_mic_windows.ps1"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\LICENSE-NOTICE"
  Delete "$INSTDIR\LICENSE-NULLSOFT.txt"
  Delete "$INSTDIR\INSTALLER-LICENSE.txt"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"

  Delete "$SMPROGRAMS\VoiceChanger\KageVox Studio.lnk"
  Delete "$SMPROGRAMS\VoiceChanger\VoiceChanger.lnk"
  Delete "$SMPROGRAMS\VoiceChanger\Nullsoft & Open-Source Licenses.lnk"
  Delete "$SMPROGRAMS\VoiceChanger\Uninstall.lnk"
  RMDir "$SMPROGRAMS\VoiceChanger"
  Delete "$DESKTOP\KageVox Studio.lnk"
  Delete "$DESKTOP\VoiceChanger.lnk"

  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\VoiceChanger"
  DeleteRegKey HKCU "Software\VoiceChanger"
SectionEnd
