"""许可证检查边界：条件许可不自动放行，机器标签不替代文章许可。"""
import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('tempomed_license',ROOT/'experiments/03_benchmark/tempomed/partner_rag/license_audit.py')
L=importlib.util.module_from_spec(spec);spec.loader.exec_module(L)


class LicenseTests(unittest.TestCase):
    def test_new_bioc_schema_pmcid_comes_from_explicit_front_fields(self):
        doc={'id':'unknown','passages':[{'infons':{'type':'front','article-id_pmc':None,
             'article-id_pmcid':'PMC456','article-id_pmcaid':'456'}}]}
        self.assertEqual(L.local_pmcid(doc),'PMC456')
        doc['passages'][0]['infons']['article-id_pmcaid']='789'
        with self.assertRaises(ValueError):L.local_pmcid(doc)

    def article(self,label='CC BY',text='Creative Commons Attribution License',credits=()):
        return {'pmid':'123','pmcid':'PMC456','title':'Fixture article','doi':'','journal':'',
            'source_path':'artifacts/data/raw/fixture.json','source_sha256':'fixture-sha',
            'old_license':label,'bioc_label':label,'statements':[{'text':text,'source':'fixture#license'}] if text else [],
            'third_party_credits':list(credits)}

    def fetched(self,url='https://creativecommons.org/licenses/by/4.0/',statement='Creative Commons Attribution License'):
        return {'status':'ok','url':'https://pmc.ncbi.nlm.nih.gov/api/oai/v1/mh/?fixture',
            'metadata':{'license_urls':[url],'statements':[statement],'publisher':'Fixture publisher'}}

    def test_nc_nd_sa_families_remain_distinct(self):
        for code in ['by','by-sa','by-nc','by-nd','by-nc-nd','by-nc-sa']:
            found,versions,_=L.detect_licenses([],['https://creativecommons.org/licenses/'+code+'/3.0/'])
            self.assertEqual(found,{L.CC_CODES[code]});self.assertEqual(versions,['3.0'])

    def test_long_nc_nd_name_is_not_downgraded_to_by(self):
        self.assertEqual(L.detect_licenses(['Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License'])[0],{'CC BY-NC-ND'})

    def test_bioc_joined_url_text_does_not_pollute_license_link(self):
        found,versions,links=L.detect_licenses(['https://creativecommons.org/licenses/by/4.0/This is open access.'])
        self.assertEqual(found,{'CC BY'});self.assertEqual(versions,['4.0'])
        self.assertEqual(links,['https://creativecommons.org/licenses/by/4.0/'])

    def test_cc0_is_not_inferred_from_generic_public_domain(self):
        self.assertEqual(L.detect_licenses(['This is in the public domain.'])[0],set())
        self.assertEqual(L.detect_licenses([],['https://creativecommons.org/publicdomain/zero/1.0/'])[0],{'CC0'})

    def test_by_statement_and_specific_url_can_prepare_but_not_upload(self):
        r=L.assess(self.article(),self.fetched())
        self.assertEqual(r['disposition'],'prepare_under_terms')
        self.assertIn('不等于已批准实际上传',r['suggested_action'])

    def test_machine_label_only_is_not_permission(self):
        r=L.assess(self.article(text=''),None)
        self.assertEqual(r['disposition'],'article_review')
        self.assertEqual(r['needs_manual_article_review'],'true')

    def test_known_nc_needs_scope_decision_not_automatic_permission(self):
        r=L.assess(self.article('CC BY-NC','Creative Commons Attribution-NonCommercial License'),
                   self.fetched('https://creativecommons.org/licenses/by-nc/4.0/','Creative Commons Attribution-NonCommercial License'))
        self.assertEqual(r['license'],'CC BY-NC')
        self.assertEqual(r['disposition'],'batch_use_scope_review')
        self.assertEqual(r['needs_project_use_confirmation'],'true')
        self.assertEqual(r['needs_manual_article_review'],'false')
        self.assertIn('未放行上传',r['suggested_action'])

    def test_no_cc_with_custom_research_terms_is_custom(self):
        r=L.assess(self.article('NO-CC CODE','Unrestricted research reuse is permitted while the resource centre is active.'),None)
        self.assertEqual(r['license'],'CUSTOM');self.assertEqual(r['needs_manual_article_review'],'true')

    def test_no_cc_does_not_mean_prohibited_or_assumed_permission(self):
        r=L.assess(self.article('NO-CC CODE',''),None)
        self.assertEqual(r['license'],'NO-CC');self.assertEqual(r['disposition'],'additional_basis_or_permission')
        self.assertIn('NO-CC不等于禁止',r['uncertainty_reason'])

    def test_conflicting_local_and_official_licenses_require_review(self):
        r=L.assess(self.article(),self.fetched('https://creativecommons.org/licenses/by-nc/4.0/','Creative Commons Attribution-NonCommercial License'))
        self.assertEqual(r['verification_status'],'conflicting_evidence')
        self.assertEqual(r['disposition'],'article_review')

    def test_article_by_and_data_cc0_are_different_scopes(self):
        text=('This article uses the Creative Commons Attribution License https://creativecommons.org/licenses/by/4.0/. '
              'The Creative Commons Public Domain Dedication waiver https://creativecommons.org/publicdomain/zero/1.0/ '
              'applies to the data made available in this article.')
        r=L.assess(self.article(text=text),self.fetched())
        self.assertEqual(r['license'],'CC BY');self.assertEqual(r['data_license'],'CC0')
        self.assertEqual(r['license_versions'],'4.0');self.assertEqual(r['disposition'],'prepare_under_terms')

    def test_generic_attribution_after_precise_nc_sa_is_not_separate_by(self):
        text=('This article uses CC BY-NC-SA defined by the Creative Commons Attribution License.'
              'https://creativecommons.org/licenses/by-nc-sa/4.0/')
        self.assertEqual(L.detect_licenses([text])[0],{'CC BY-NC-SA'})

    def test_by_url_and_noncommercial_text_remain_conflicting(self):
        r=L.assess(self.article(text='Creative Commons Attribution Noncommercial License'),self.fetched())
        self.assertEqual(r['license'],'CONFLICT');self.assertEqual(r['needs_manual_article_review'],'true')

    def test_third_party_permission_not_automatically_covered_by_article_cc(self):
        r=L.assess(self.article(credits=['Figure reproduced with permission']),self.fetched())
        self.assertEqual(r['disposition'],'article_review')

    def test_missing_version_url_is_not_invented(self):
        r=L.assess(self.article(),None)
        self.assertEqual(r['license_urls'],'');self.assertEqual(r['license_versions'],'')
        self.assertEqual(r['disposition'],'article_review')

    def xml(self,body=''):
        return '''<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><GetRecord><record><metadata>
        <article xmlns="https://jats.nlm.nih.gov/ns/archiving/1.4/" xmlns:xlink="http://www.w3.org/1999/xlink"><front>
        <journal-meta><publisher><publisher-name>Publisher</publisher-name></publisher></journal-meta><article-meta>
        <article-id pub-id-type="pmcid">PMC456</article-id><article-id pub-id-type="pmid">123</article-id>
        <permissions><copyright-statement>Copyright Author</copyright-statement><license><license-p>Creative Commons Attribution License
        <ext-link xlink:href="https://creativecommons.org/licenses/by/4.0/">license</ext-link></license-p></license></permissions>
        </article-meta></front>'''+body+'''</article></metadata></record></GetRecord></OAI-PMH>'''

    def test_namespaced_front_matter_identifiers_and_license_url(self):
        r=L.parse_front_matter(self.xml(),'123','PMC456')
        self.assertEqual(r['publisher'],'Publisher')
        self.assertEqual(r['license_urls'],['https://creativecommons.org/licenses/by/4.0/'])

    def test_wrong_identity_and_full_text_are_rejected(self):
        with self.assertRaises(ValueError):L.parse_front_matter(self.xml(),'999','PMC456')
        with self.assertRaises(ValueError):L.parse_front_matter(self.xml('<body>Not allowed</body>'),'123','PMC456')


if __name__=='__main__':unittest.main()
