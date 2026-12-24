-- Batting lines by age, for hitters with a known birth date. Age is as of 30 June.
SELECT b.playerID AS player, b.yearID AS season,
       b.yearID - p.birthYear - CASE WHEN p.birthMonth > 6 THEN 1 ELSE 0 END AS age,
       sum(b.AB + b.BB + coalesce(b.HBP, 0) + coalesce(b.SF, 0)) AS pa,
       sum(0.69 * (b.BB - coalesce(b.IBB, 0)) + 0.72 * coalesce(b.HBP, 0)
           + 0.88 * (b.H - b."2B" - b."3B" - b.HR) + 1.25 * b."2B" + 1.58 * b."3B" + 2.03 * b.HR) AS woba_sum,
       sum(b.AB + b.BB - coalesce(b.IBB, 0) + coalesce(b.SF, 0) + coalesce(b.HBP, 0)) AS woba_pa
FROM read_csv('{lahman}/core/Batting.csv', header = true, sample_size = -1) b
JOIN read_csv('{lahman}/core/People.csv', header = true, sample_size = -1) p USING (playerID)
WHERE b.yearID BETWEEN 1974 AND 2019 AND p.birthYear IS NOT NULL
  AND b.playerID NOT IN (
      SELECT playerID FROM read_csv('{lahman}/core/Pitching.csv', header = true, sample_size = -1)
      GROUP BY playerID HAVING sum(G) > 20)
GROUP BY ALL
HAVING pa > 0
