from models.inference import JobMarketAI
from models.config import ModelConfig


def run_comprehensive_tests():
    print('Loading JobMarketAI...')
    cfg = ModelConfig()   # paths resolved automatically from config.py
    ai = JobMarketAI(cfg=cfg)

    test_cases = [
        {'name': 'Backend Developer',
         'skills': ['java', 'spring_boot', 'hibernate', 'sql', 'git'],
         'target': 'software_engineer'},
        {'name': 'Frontend Developer',
         'skills': ['javascript', 'react', 'html', 'css', 'typescript'],
         'target': 'frontend_developer'},
        {'name': 'Data Scientist',
         'skills': ['python', 'pandas', 'numpy', 'machine_learning', 'sql'],
         'target': 'ml_engineer'},
        {'name': 'DevOps / Cloud Engineer',
         'skills': ['docker', 'kubernetes', 'aws', 'jenkins', 'linux'],
         'target': 'cloud_architect'},
        {'name': 'Mobile App Developer',
         'skills': ['swift', 'kotlin', 'java', 'ios', 'android_studio'],
         'target': 'mobile_developer'},
        {'name': 'Full Stack Developer',
         'skills': ['react', 'nodejs', 'mongodb', 'javascript', 'typescript', 'express'],
         'target': 'senior_engineer'},
    ]

    for i, tc in enumerate(test_cases, 1):
        print()
        print('='*55)
        print(f"TEST SUITE {i}: {tc['name']}")
        print(f"Input Skills  : {tc['skills']}")
        print(f"Target Profile: {tc['target']}")
        print('='*55)
        print('\n[1] Profile Recommendation (Top 3):')
        for r in ai.profile_recommendation(tc['skills'], topk=3):
            print(f"  - {r['profile']:<20} {r['confidence']:.4f}")
        print('\n[2] Skill Importance (Top 5):')
        for r in ai.skill_importance(tc['skills'])[:5]:
            print(f"  - {r['skill']:<20} {r['score']:.4f}")
        print('\n[3] Skill Liaison (Top 5):')
        for r in ai.skill_liaison(tc['skills'], topk=5):
            print(f"  - {r['skill']:<20} {r['score']:.4f}")
        print('\n[4] Upskilling to target (Top 5):')
        for r in ai.upskilling(tc['skills'], target_profile=tc['target'], topk=5):
            print(f"  - {r['skill']:<20} {r['score']:.4f}")
        print('\n[5] Explore Skills (Top 5):')
        for r in ai.explore_skills(tc['skills'], topk=5):
            print(f"  - {r['skill']:<20} {r['score']:.4f}")


def run_job_match_tests():
    print('Loading JobMarketAI...')
    cfg = ModelConfig()   # paths resolved automatically from config.py
    ai = JobMarketAI(cfg=cfg)

    match_cases = [
        {
            'name': 'Data Engineer - strong candidate',
            'candidate': ['python', 'pytorch', 'tensorflow', 'pandas', 'numpy',
                          'scikit-learn', 'sql', 'docker', 'git', 'linux',
                          'jupyter', 'matplotlib'],
            'job':       ['python', 'spark', 'sql', 'kubernetes', 'mlflow',
                          'airflow', 'dbt', 'scala', 'aws', 'terraform',
                          'ci_cd', 'pytorch'],
        },
        {
            'name': 'Frontend role - backend developer applying',
            'candidate': ['python', 'django', 'postgresql', 'redis', 'docker',
                          'linux', 'git', 'rest_api'],
            'job':       ['react', 'typescript', 'css', 'html', 'webpack',
                          'jest', 'figma', 'nodejs'],
        },
        {
            'name': 'ML Engineer - near-perfect match',
            'candidate': ['python', 'pytorch', 'tensorflow', 'scikit-learn',
                          'docker', 'kubernetes', 'mlflow', 'sql', 'git',
                          'linux', 'pandas', 'numpy'],
            'job':       ['python', 'pytorch', 'tensorflow', 'mlflow',
                          'docker', 'kubernetes', 'sql', 'pandas'],
        },
        {
            'name': 'DevOps role - partial overlap',
            'candidate': ['python', 'linux', 'git', 'docker', 'bash'],
            'job':       ['kubernetes', 'terraform', 'ansible', 'aws',
                          'ci_cd', 'prometheus', 'grafana', 'docker'],
        },
    ]

    for i, tc in enumerate(match_cases, 1):
        print()
        print('='*60)
        print(f"JOB MATCH TEST {i}: {tc['name']}")
        print(f"Candidate : {tc['candidate']}")
        print(f"Job Req.  : {tc['job']}")
        print('='*60)

        result = ai.job_match_score(tc['candidate'], tc['job'])
        s = result['stats']
        print(f"\n  SCORE : {result['score']:.1f} / 100")
        print(f"  Stats : {s['exact_matches']} matched  |  "
              f"{s['similar_matches']} similar  |  "
              f"{s.get('learnable_matches', 0)} learnable  |  "
              f"{s['missing']} missing  "
              f"(out of {s['total_job_skills']} job skills)")
        print('\n  Breakdown:')
        for b in result['breakdown']:
            if b['status'] == 'matched':
                icon = '+'
            elif b['status'] == 'similar':
                icon = '~'
            elif b['status'] == 'learnable':
                icon = '?'
            else:
                icon = '-'
            detail = ''
            if b['status'] in ('similar', 'learnable') and b['best_match']:
                detail = f"  -> via: {b['best_match']} ({b['similarity']:.2f})"
            elif b['status'] == 'missing' and b['best_match']:
                detail = f"  -> closest: {b['best_match']} ({b['similarity']:.2f})"
            print(f"    [{icon}] {b['skill']:<22} "
                  f"importance={b['importance_pct']:5.1f}%  "
                  f"match={b['match_score']:.2f}{detail}")


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'match':
        run_job_match_tests()
    else:
        run_comprehensive_tests()
