# Label audit: compare TCGA/slide_labels.csv with WHO-2021 classes derived from molecular data.
# Molecular source: cBioPortal study lgggbm_tcga_pub (Ceccarelli et al., Cell 2016), flattened to
# molecular_cbioportal_per_patient.csv (raw API responses in raw/).
# Run from the repo root:  powershell -File project\label_audit\label_audit.ps1

$ErrorActionPreference = 'Stop'
$dir = 'project\label_audit'
$names = @{ subtype_1 = 'Glioblastoma'; subtype_2 = 'Astrocytoma'; subtype_3 = 'Oligodendroglioma' }

$mol = @{}
Import-Csv "$dir\molecular_cbioportal_per_patient.csv" | ForEach-Object { $mol[$_.patient_id] = $_ }

function Get-Who2021($m) {
    if (-not $m) { return @('unknown', 'patient not in the molecular table') }
    $sub = $m.IDH_CODEL_SUBTYPE
    $idh = $m.IDH_STATUS
    if ($sub -eq 'IDHmut-codel') { return @('Oligodendroglioma', 'IDH-mutant, 1p/19q codeleted') }
    if ($sub -eq 'IDHmut-non-codel') { return @('Astrocytoma', "IDH-mutant, not codeleted ($($m.GRADE))") }
    if ($sub -eq 'IDHwt' -or (-not $sub -and $idh -eq 'WT')) {
        if ($m.GRADE -eq 'G4') { return @('Glioblastoma', 'IDH-wildtype, grade 4') }
        $c710 = $m.CHR_7_GAIN_CHR_10_LOSS -eq 'Gain chr 7 & loss chr 10'
        $tert = $m.TERT_PROMOTER_STATUS -eq 'Mutant'
        if ($c710 -or $tert) {
            $why = @(); if ($c710) { $why += '+7/-10' }; if ($tert) { $why += 'TERT promoter mutant' }
            return @('Glioblastoma', "IDH-wildtype $($m.GRADE) with $($why -join ' and ') (molecular GBM)")
        }
        return @('unclear', "IDH-wildtype $($m.GRADE) without +7/-10 or TERT mutation (EGFR amplification not available)")
    }
    if (-not $sub -and $idh -eq 'Mutant') { return @('unclear', 'IDH-mutant, 1p/19q status missing') }
    return @('unknown', 'IDH status missing')
}

$rows = Import-Csv 'TCGA\slide_labels.csv' | ForEach-Object {
    $patId = $_.slide_id.Substring(0, 12)
    $m = $mol[$patId]
    $who = Get-Who2021 $m
    $label = $names[$_.label]
    $agree = if ($who[0] -in 'unknown', 'unclear') { $who[0] } elseif ($who[0] -eq $label) { 'yes' } else { 'NO' }
    [pscustomobject][ordered]@{
        slide_id = $_.slide_id; patient_id = $patId; slide_type = ($_.slide_id -split '-')[5].Substring(0, 2)
        label = $label; who2021 = $who[0]; agree = $agree; reason = $who[1]
        old_histology = $m.HISTOLOGICAL_DIAGNOSIS; grade = $m.GRADE; idh_codel = $m.IDH_CODEL_SUBTYPE
        chr7_10 = $m.CHR_7_GAIN_CHR_10_LOSS; tert = $m.TERT_PROMOTER_STATUS; atrx = $m.ATRX_STATUS; study = $m.STUDY
    }
}
$rows | Export-Csv -NoTypeInformation -Encoding utf8 "$dir\label_audit_per_slide.csv"

# one row per patient (labels never conflict within a patient)
$pat = $rows | Group-Object patient_id | ForEach-Object {
    $r = $_.Group[0] | Select-Object * -ExcludeProperty slide_id, slide_type
    $r | Add-Member n_slides $_.Count
    $r | Add-Member slide_types (($_.Group.slide_type | Sort-Object -Unique) -join '+')
    $r
}
$pat | Export-Csv -NoTypeInformation -Encoding utf8 "$dir\label_audit_per_patient.csv"

function Show-Crosstab($data, $rowKey, $colKey, $title) {
    "`n== $title (rows = $rowKey, columns = $colKey)"
    $cols = $data | ForEach-Object { $_.$colKey } | Sort-Object -Unique
    $data | Group-Object $rowKey | ForEach-Object {
        $o = [ordered]@{ $rowKey = $_.Name; n = $_.Count }
        foreach ($c in $cols) { $o[$(if ($c) { $c } else { '(blank)' })] = @($_.Group | Where-Object { $_.$colKey -eq $c }).Count }
        [pscustomobject]$o
    } | Format-Table -AutoSize | Out-String -Width 220
}

"slides: $($rows.Count), patients: $($pat.Count), patients in molecular table: $(@($pat | Where-Object { $mol.ContainsKey($_.patient_id) }).Count)"
Show-Crosstab $pat 'label' 'who2021' 'PATIENTS: our label vs WHO 2021'
Show-Crosstab $pat 'label' 'old_histology' 'PATIENTS: our label vs TCGA histology'
Show-Crosstab $rows 'label' 'who2021' 'SLIDES: our label vs WHO 2021'
"`n== Patients whose label disagrees with WHO 2021"
$pat | Where-Object agree -eq 'NO' | Sort-Object label, who2021 |
    Select-Object patient_id, n_slides, slide_types, label, who2021, old_histology, grade, reason | Format-Table -AutoSize | Out-String -Width 250
"`n== Patients that cannot be decided"
$pat | Where-Object agree -in 'unknown', 'unclear' |
    Select-Object patient_id, n_slides, label, who2021, old_histology, grade, reason | Format-Table -AutoSize | Out-String -Width 250
