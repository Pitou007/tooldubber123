; Inno Setup 6 Installer Script for Hakz Tool v1.0.0
; Build after running scripts\build_release.ps1 (which populates dist\HakzTool).

#define MyAppName "Hakz Tool"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "HakzTool"
#define MyAppExeName "HakzTool.exe"

[Setup]
AppId={{8E2C7B31-4B5D-4D62-9F8A-4D2E641B1000}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\Hakz Tool
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
InfoAfterFile=..\docs\INSTALLER_GUIDE.md
OutputDir=..\release
OutputBaseFilename=HakzTool_Setup_{#MyAppVersion}
SetupIconFile=..\assets\hakz_tool.ico
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\HakzTool\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\_internal\assets\hakz_tool.ico"
Name: "{group}\User Guide"; Filename: "{app}\_internal\docs\USER_GUIDE.md"
Name: "{group}\Troubleshooting Guide"; Filename: "{app}\_internal\docs\TROUBLESHOOTING.md"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\_internal\assets\hakz_tool.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
