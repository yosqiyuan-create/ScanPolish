property appTitle : "ScanPolish by Urushihara v1.0"

on run
	set c to button returned of (display dialog "補正するものを選んでください。" & return & return & "（このアイコンに PDF / JPG やフォルダをドラッグしても使えます）" with title appTitle buttons {"キャンセル", "フォルダを選ぶ", "ファイルを選ぶ"} default button 3 cancel button 1)
	if c is "ファイルを選ぶ" then
		set theItems to choose file with prompt "PDF / JPG を選んでください（複数選べます）" with multiple selections allowed
	else
		set theItems to {choose folder with prompt "フォルダを選んでください"}
	end if
	processItems(theItems)
end run

on open theItems
	processItems(theItems)
end open

on processItems(theItems)
	set s to button returned of (display dialog "補正の強さを選んでください。" with title appTitle buttons {"弱", "標準", "強"} default button "標準")
	if s is "弱" then
		set st to "weak"
	else if s is "強" then
		set st to "strong"
	else
		set st to "normal"
	end if
	set w to button returned of (display dialog "歪み補正（曲がった行をまっすぐにする）をしますか？" with title appTitle buttons {"しない", "する"} default button "する")
	set extra to ""
	if w is "しない" then set extra to " --no-dewarp"
	set homeDir to POSIX path of (path to home folder)
	set args to ""
	repeat with f in theItems
		set args to args & " " & quoted form of (POSIX path of f)
	end repeat
	set cmd to "clear; " & quoted form of (homeDir & "ScanPolish/venv/bin/python") & " " & quoted form of (homeDir & "ScanPolish/scanpolish.py") & args & " --strength " & st & extra & " --notify; echo; echo '終わりました。このウィンドウは閉じてかまいません。'"
	tell application "Terminal"
		activate
		do script cmd
	end tell
end processItems
