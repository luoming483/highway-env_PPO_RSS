"""Local composite font: Times Latin + SimSun Chinese; never redistribute fonts.

Mathtext's ordinary-text fallback does not reliably handle Chinese on this
Matplotlib build. Merge glyphs locally, preserving Times metrics and SimSun
outlines. Mathematics still uses STIX. Requires the installed Windows fonts.
"""
from pathlib import Path
import os
from fontTools.ttLib import TTFont
from fontTools.subset import Subsetter, Options
from fontTools.ttLib.scaleUpem import scale_upem
from fontTools.merge import Merger
from matplotlib import font_manager

def register():
    cache=Path(os.environ.get('LOCALAPPDATA',Path.home()))/'chapter2_figure_fonts'
    cache.mkdir(parents=True,exist_ok=True)
    dest=cache/'ThesisTimesSimSun.ttf'
    if not dest.exists():
        latin=TTFont('C:/Windows/Fonts/times.ttf')
        chinese=TTFont('C:/Windows/Fonts/simsun.ttc',fontNumber=0)
        # Exclude Latin glyphs from SimSun: original Times shapes are retained.
        chars=set(chinese.getBestCmap())-set(latin.getBestCmap())
        opt=Options();opt.layout_features=[]
        sub=Subsetter(options=opt);sub.populate(unicodes=chars);sub.subset(chinese)
        scale_upem(chinese,latin['head'].unitsPerEm)
        for font in [latin,chinese]:
            for tag in list(font.keys()):
                if tag not in ['GlyphOrder','head','hhea','maxp','OS/2','hmtx','cmap','loca','glyf','name','post']:
                    del font[tag]
        a=cache/'latin.ttf';b=cache/'chinese.ttf';latin.save(a);chinese.save(b)
        merged=Merger().merge([str(a),str(b)])
        for nid,value in [(1,'Thesis Times SimSun'),(2,'Regular'),(3,'ThesisTimesSimSun-local'),(4,'Thesis Times SimSun'),(6,'ThesisTimesSimSun')]:
            merged['name'].setName(value,nid,3,1,0x409)
            merged['name'].setName(value,nid,1,0,0)
        merged.save(dest)
    font_manager.fontManager.addfont(str(dest))
    return 'Thesis Times SimSun'
